#![deny(clippy::all)]
#![allow(non_snake_case)]
#![allow(clippy::too_many_arguments)]

use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom, Error as IoError, ErrorKind};
use std::slice;
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::*;
use napi_derive::napi;

use symphonia::core::audio::{AudioBufferRef, Signal, SignalSpec};
use symphonia::core::codecs::{Decoder, DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use rubato::{Resampler, SincFixedIn, SincInterpolationType, SincInterpolationParameters, WindowFunction};

const INITIAL_BUFFER_CAPACITY: usize = 1024 * 1024;
const PROBE_THRESHOLD: usize = 1024;
const MAX_DECODE_RETRIES: usize = 10;
const SAMPLE_MAX: f32 = 32767.0;

type PlanarBuffer = Vec<Vec<f32>>;

#[derive(Clone)]
struct SharedBuffer {
  data: Arc<Mutex<VecDeque<u8>>>,
  eos: Arc<Mutex<bool>>,
}

impl SharedBuffer {
  fn new() -> Self {
    Self {
      data: Arc::new(Mutex::new(VecDeque::with_capacity(INITIAL_BUFFER_CAPACITY))),
      eos: Arc::new(Mutex::new(false)),
    }
  }
}

struct StreamingSource {
  buffer: SharedBuffer,
}

impl Read for StreamingSource {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut inner = self.buffer.data.lock().unwrap();
    if inner.is_empty() {
      return if *self.buffer.eos.lock().unwrap() {
        Ok(0)
      } else {
        Err(IoError::new(ErrorKind::WouldBlock, "Need more data"))
      };
    }

    let (front, back) = inner.as_slices();
    let to_copy = buf.len().min(front.len() + back.len());
    let front_copy = to_copy.min(front.len());

    buf[..front_copy].copy_from_slice(&front[..front_copy]);
    if front_copy < to_copy {
      buf[front_copy..to_copy].copy_from_slice(&back[..to_copy - front_copy]);
    }
    inner.drain(..to_copy);
    Ok(to_copy)
  }
}

impl Seek for StreamingSource {
  fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
    Err(IoError::new(ErrorKind::Unsupported, "Seek not supported"))
  }
}

impl MediaSource for StreamingSource {
  fn is_seekable(&self) -> bool { false }
  fn byte_len(&self) -> Option<u64> { None }
}

#[napi(object)]
pub struct DecodeResult {
  pub samples: Buffer,
  pub sample_rate: u32,
  pub channels: u32,
}

#[napi]
pub struct SymphoniaDecoder {
  buffer: SharedBuffer,
  format_reader: Option<Box<dyn FormatReader>>,
  decoder: Option<Box<dyn Decoder>>,
  track_id: Option<u32>,
  is_probed: bool,

  target_rate: u32,
  target_channels: usize,
  resampler: Option<SincFixedIn<f32>>,

  input_accumulator: PlanarBuffer,
  final_output_buffer: Vec<i16>,
}

#[napi]
impl SymphoniaDecoder {
  #[napi(constructor)]
  pub fn new() -> Self {
    Self {
      buffer: SharedBuffer::new(),
      format_reader: None,
      decoder: None,
      track_id: None,
      is_probed: false,
      target_rate: 48000,
      target_channels: 2,
      resampler: None,
      input_accumulator: vec![Vec::with_capacity(2048); 2],
      final_output_buffer: Vec::with_capacity(4096),
    }
  }

  #[napi]
  pub fn push(&mut self, chunk: Buffer) -> Result<()> {
    self.buffer.data.lock().unwrap().extend(chunk.as_ref());
    Ok(())
  }

  #[napi]
  pub fn close_input(&mut self) -> Result<()> {
    *self.buffer.eos.lock().unwrap() = true;
    Ok(())
  }

  #[napi(getter)]
  pub fn buffered_bytes(&self) -> u32 {
    self.buffer.data.lock().unwrap().len() as u32
  }

  #[napi]
  pub fn initialize(&mut self, codec_registry_hint: Option<String>) -> Result<bool> {
    if self.is_probed { return Ok(true); }
    if self.buffer.data.lock().unwrap().len() < PROBE_THRESHOLD { return Ok(false); }

    let mss = MediaSourceStream::new(
      Box::new(StreamingSource { buffer: self.buffer.clone() }),
      Default::default(),
    );

    let mut hint = Hint::new();
    if let Some(ext) = codec_registry_hint {
        if !ext.is_empty() {
            hint.with_extension(&ext);
        }
    }

    match symphonia::default::get_probe().format(
      &hint,
      mss,
      &FormatOptions { enable_gapless: true, ..Default::default() },
      &MetadataOptions::default(),
    ) {
      Ok(probed) => {
        let reader = probed.format;
        let track_info = reader.tracks().iter()
          .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
          .map(|t| (t.id, t.codec_params.clone()));

        if let Some((id, params)) = track_info {
          self.decoder = Some(symphonia::default::get_codecs()
            .make(&params, &DecoderOptions { verify: false })
            .map_err(|e| Error::from_reason(e.to_string()))?);
          self.track_id = Some(id);
          self.format_reader = Some(reader);

          let source_rate = params.sample_rate.unwrap_or(48000);
          if source_rate != self.target_rate {
             let params = SincInterpolationParameters {
                sinc_len: 256,
                f_cutoff: 0.95,
                interpolation: SincInterpolationType::Linear,
                oversampling_factor: 256,
                window: WindowFunction::BlackmanHarris2,
            };

            let chunk_size = 1024;
            let resampler = SincFixedIn::<f32>::new(
                self.target_rate as f64 / source_rate as f64,
                2.0,
                params,
                chunk_size,
                self.target_channels,
            ).map_err(|e| Error::from_reason(format!("Failed to create resampler: {}", e)))?;

            self.resampler = Some(resampler);
          }

          self.is_probed = true;
          Ok(true)
        } else {
          Err(Error::from_reason("No audio track found"))
        }
      }
      Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::WouldBlock => Ok(false),
      Err(e) => Err(Error::from_reason(format!("Probe failed: {}", e))),
    }
  }

  #[napi]
  pub fn decode(&mut self) -> Result<Option<DecodeResult>> {
    if !self.is_probed { return Ok(None); }

    let reader = self.format_reader.as_mut().unwrap();
    let decoder = self.decoder.as_mut().unwrap();
    let track_id = self.track_id.unwrap();

    self.final_output_buffer.clear();

    for _ in 0..MAX_DECODE_RETRIES {

      // Flush Resampler logic
      if let Some(resampler) = &mut self.resampler {
         while self.input_accumulator[0].len() >= resampler.input_frames_next() {
            let frames_needed = resampler.input_frames_next();

            let mut waves_in = vec![Vec::with_capacity(frames_needed); self.target_channels];
            for ch in 0..self.target_channels {
                let drain_iter = self.input_accumulator[ch].drain(0..frames_needed);
                waves_in[ch].extend(drain_iter);
            }

            match resampler.process(&waves_in, None) {
                Ok(waves_out) => {
                    if !waves_out.is_empty() && !waves_out[0].is_empty() {
                         let frames = waves_out[0].len();
                         self.final_output_buffer.reserve(frames * self.target_channels);

                         for i in 0..frames {
                             for ch in 0..self.target_channels {
                                 let sample = waves_out[ch][i];
                                 let s = (sample.clamp(-1.0, 1.0) * SAMPLE_MAX).round() as i16;
                                 self.final_output_buffer.push(s);
                             }
                         }
                    }
                },
                Err(e) => return Err(Error::from_reason(format!("Resampling failed: {}", e))),
            }
         }
      }

      if !self.final_output_buffer.is_empty() {
          break;
      }

      match reader.next_packet() {
        Ok(packet) => {
          if packet.track_id() != track_id { continue; }

          match decoder.decode(&packet) {
            Ok(decoded) => {
               copy_to_planar(&decoded, &mut self.input_accumulator, self.target_channels);

               if self.resampler.is_none() {
                   let frames = self.input_accumulator[0].len();
                   self.final_output_buffer.reserve(frames * self.target_channels);
                   for i in 0..frames {
                       for ch in 0..self.target_channels {
                           let sample = self.input_accumulator[ch][i];
                           let s = (sample.clamp(-1.0, 1.0) * SAMPLE_MAX).round() as i16;
                           self.final_output_buffer.push(s);
                       }
                   }
                   for ch in 0..self.target_channels {
                       self.input_accumulator[ch].clear();
                   }
                   break;
               }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(Error::from_reason(format!("Decode failed: {}", e))),
          }
        }
        Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::WouldBlock => break,
        Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
        Err(_) => break,
      }
    }

    if self.final_output_buffer.is_empty() {
        return Ok(None);
    }

    let byte_len = self.final_output_buffer.len() * 2;
    let ptr = self.final_output_buffer.as_ptr() as *const u8;
    let byte_slice = unsafe { slice::from_raw_parts(ptr, byte_len) };

    Ok(Some(DecodeResult {
      samples: Buffer::from(byte_slice),
      sample_rate: self.target_rate,
      channels: self.target_channels as u32,
    }))
  }

  #[napi]
  pub fn flush(&mut self) -> Result<()> {
    self.buffer.data.lock().unwrap().clear();
    *self.buffer.eos.lock().unwrap() = false;
    for buf in &mut self.input_accumulator {
        buf.clear();
    }
    self.final_output_buffer.clear();
    Ok(())
  }

  #[napi]
  pub fn free(&mut self) {
    self.format_reader = None;
    self.decoder = None;
    self.resampler = None;
    self.final_output_buffer.clear();
    self.final_output_buffer.shrink_to_fit();
  }

  #[napi(getter)]
  pub fn is_probed(&self) -> bool {
    self.is_probed
  }
}

fn copy_to_planar(decoded: &AudioBufferRef<'_>, accum: &mut PlanarBuffer, target_channels: usize) {
    let spec = decoded.spec();
    let src_channels = spec.channels.count();
    let frames = decoded.frames();

    for ch_buf in accum.iter_mut() {
        ch_buf.reserve(frames);
    }

    macro_rules! process_planar {
        ($buf:expr, $convert:expr) => {{
             for i in 0..frames {
                 let left_sample = $convert($buf.chan(0)[i]);
                 let right_sample = if src_channels > 1 {
                     $convert($buf.chan(1)[i])
                 } else {
                     left_sample
                 };

                 if target_channels >= 1 { accum[0].push(left_sample); }
                 if target_channels >= 2 { accum[1].push(right_sample); }
             }
        }};
    }

    match decoded {
        AudioBufferRef::F32(b) => process_planar!(b, |s: f32| s),
        AudioBufferRef::S16(b) => process_planar!(b, |s: i16| (s as f32) / 32767.0),
        AudioBufferRef::U8(b)  => process_planar!(b, |s: u8| ((s as f32) - 128.0) / 128.0),
        AudioBufferRef::S24(b) => process_planar!(b, |s: symphonia::core::sample::i24| (s.inner() as f32) / 8388607.0),
        AudioBufferRef::S32(b) => process_planar!(b, |s: i32| (s as f32) / 2147483647.0),
        AudioBufferRef::F64(b) => process_planar!(b, |s: f64| s as f32),
        _ => {}
    }
}