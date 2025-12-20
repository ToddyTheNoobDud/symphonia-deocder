#![deny(clippy::all)]
#![allow(non_snake_case)]
#![allow(clippy::too_many_arguments)]

use std::collections::VecDeque;
use std::io::{Error as IoError, ErrorKind, Read, Seek, SeekFrom};
use std::slice;
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::*;
use napi_derive::napi;

use rubato::{
  Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

use symphonia::core::audio::AudioBufferRef;
use symphonia::core::codecs::{Decoder, DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::core::audio::Signal;

const INITIAL_BUFFER_CAPACITY: usize = 1024 * 1024;
const PROBE_THRESHOLD: usize = 1024;
const MAX_DECODE_RETRIES: usize = 10;

const SAMPLE_MAX: f32 = 32767.0;

type PlanarF32 = Vec<Vec<f32>>;
type PlanarDeque = Vec<VecDeque<f32>>;

mod _functions {
  use super::*;

  #[inline]
  pub fn f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * SAMPLE_MAX).round() as i16
  }

  #[inline]
  pub fn append_interleaved_i16_from_planar_f32(
    planar: &[Vec<f32>],
    out: &mut Vec<i16>,
    channels: usize,
  ) {
    if channels == 0 || planar.is_empty() || planar[0].is_empty() {
      return;
    }
    let frames = planar[0].len();
    out.reserve(frames * channels);

    for i in 0..frames {
      for ch in 0..channels {
        let s = planar.get(ch).and_then(|v| v.get(i)).copied().unwrap_or(0.0);
        out.push(f32_to_i16(s));
      }
    }
  }

  pub fn append_interleaved_i16_from_decoded(
    decoded: &AudioBufferRef<'_>,
    out: &mut Vec<i16>,
    target_channels: usize,
  ) {
    if target_channels == 0 {
      return;
    }

    let frames = decoded.frames();
    out.reserve(frames * target_channels);

    macro_rules! process {
      ($buf:expr, $to_f32:expr) => {{
        let src_channels = $buf.spec().channels.count();
        for i in 0..frames {
          let l = $to_f32($buf.chan(0)[i]);
          let r = if src_channels > 1 {
            $to_f32($buf.chan(1)[i])
          } else {
            l
          };

          if target_channels >= 1 {
            out.push(f32_to_i16(l));
          }
          if target_channels >= 2 {
            out.push(f32_to_i16(r));
          }
        }
      }};
    }

    match decoded {
      AudioBufferRef::F32(b) => process!(b, |s: f32| s),
      AudioBufferRef::F64(b) => process!(b, |s: f64| s as f32),
      AudioBufferRef::S16(b) => process!(b, |s: i16| (s as f32) / 32767.0),
      AudioBufferRef::U8(b) => process!(b, |s: u8| ((s as f32) - 128.0) / 128.0),
      AudioBufferRef::S24(b) => process!(b, |s: symphonia::core::sample::i24| {
        (s.inner() as f32) / 8388607.0
      }),
      AudioBufferRef::S32(b) => process!(b, |s: i32| (s as f32) / 2147483647.0),
      _ => {}
    }
  }

  pub fn push_decoded_as_planar_f32(
    decoded: &AudioBufferRef<'_>,
    accum: &mut PlanarDeque,
    target_channels: usize,
  ) {
    if target_channels == 0 || accum.is_empty() {
      return;
    }

    let frames = decoded.frames();
    for ch in 0..target_channels.min(accum.len()) {
      accum[ch].reserve(frames);
    }

    macro_rules! process {
      ($buf:expr, $to_f32:expr) => {{
        let src_channels = $buf.spec().channels.count();
        for i in 0..frames {
          let l = $to_f32($buf.chan(0)[i]);
          let r = if src_channels > 1 {
            $to_f32($buf.chan(1)[i])
          } else {
            l
          };

          if target_channels >= 1 {
            accum[0].push_back(l);
          }
          if target_channels >= 2 && accum.len() >= 2 {
            accum[1].push_back(r);
          }
        }
      }};
    }

    match decoded {
      AudioBufferRef::F32(b) => process!(b, |s: f32| s),
      AudioBufferRef::F64(b) => process!(b, |s: f64| s as f32),
      AudioBufferRef::S16(b) => process!(b, |s: i16| (s as f32) / 32767.0),
      AudioBufferRef::U8(b) => process!(b, |s: u8| ((s as f32) - 128.0) / 128.0),
      AudioBufferRef::S24(b) => process!(b, |s: symphonia::core::sample::i24| {
        (s.inner() as f32) / 8388607.0
      }),
      AudioBufferRef::S32(b) => process!(b, |s: i32| (s as f32) / 2147483647.0),
      _ => {}
    }
  }

  #[inline]
  pub fn ensure_planar_deque_len(accum: &mut PlanarDeque, channels: usize, per_ch_capacity: usize) {
    if accum.len() == channels {
      return;
    }
    accum.clear();
    accum.extend((0..channels).map(|_| VecDeque::with_capacity(per_ch_capacity)));
  }

  #[inline]
  pub fn ensure_planar_vec_len(bufs: &mut PlanarF32, channels: usize, per_ch_capacity: usize) {
    if bufs.len() == channels {
      return;
    }
    bufs.clear();
    bufs.extend((0..channels).map(|_| Vec::with_capacity(per_ch_capacity)));
  }
}

#[derive(Default)]
struct BufferState {
  data: VecDeque<u8>,
  eos: bool,

  probe_cursor: usize,
  committed: bool,
}

#[derive(Clone)]
struct SharedBuffer {
  state: Arc<Mutex<BufferState>>,
}

impl SharedBuffer {
  fn new() -> Self {
    Self {
      state: Arc::new(Mutex::new(BufferState {
        data: VecDeque::with_capacity(INITIAL_BUFFER_CAPACITY),
        eos: false,
        probe_cursor: 0,
        committed: false,
      })),
    }
  }

  fn push(&self, bytes: &[u8]) {
    self.state.lock().unwrap().data.extend(bytes);
  }

  fn close(&self) {
    self.state.lock().unwrap().eos = true;
  }

  fn clear_data_preserve_mode(&self) {
    let mut s = self.state.lock().unwrap();
    s.data.clear();
    s.eos = false;
    s.probe_cursor = 0;
  }

  fn start_probe_mode(&self) {
    let mut s = self.state.lock().unwrap();
    s.committed = false;
    s.probe_cursor = 0;
  }

  fn reset_probe_cursor(&self) {
    let mut s = self.state.lock().unwrap();
    s.probe_cursor = 0;
  }

  fn commit_probe(&self) {
    let mut s = self.state.lock().unwrap();
    if s.committed {
      return;
    }
    if s.probe_cursor > 0 {
      let drain = s.probe_cursor.min(s.data.len());
      s.data.drain(..drain);
    }
    s.probe_cursor = 0;
    s.committed = true;
  }

  fn available_bytes(&self) -> usize {
    let s = self.state.lock().unwrap();
    if s.committed {
      s.data.len()
    } else {
      s.data.len().saturating_sub(s.probe_cursor)
    }
  }
}

struct StreamingSource {
  buffer: SharedBuffer,
}

impl StreamingSource {
  fn copy_from_deque_at(deque: &VecDeque<u8>, start: usize, dst: &mut [u8]) -> usize {
    if start >= deque.len() || dst.is_empty() {
      return 0;
    }

    let (front, back) = deque.as_slices();
    let total = front.len() + back.len();
    if start >= total {
      return 0;
    }

    let max_copy = dst.len().min(total - start);

    if start < front.len() {
      let f_off = start;
      let f_avail = front.len() - f_off;
      let f_copy = max_copy.min(f_avail);
      dst[..f_copy].copy_from_slice(&front[f_off..f_off + f_copy]);

      let rem = max_copy - f_copy;
      if rem > 0 {
        dst[f_copy..f_copy + rem].copy_from_slice(&back[..rem]);
      }
      max_copy
    } else {
      let b_off = start - front.len();
      let b_avail = back.len().saturating_sub(b_off);
      let b_copy = max_copy.min(b_avail);
      dst[..b_copy].copy_from_slice(&back[b_off..b_off + b_copy]);
      b_copy
    }
  }
}

impl Read for StreamingSource {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut s = self.buffer.state.lock().unwrap();

    if s.committed {
      if s.data.is_empty() {
        return if s.eos {
          Ok(0)
        } else {
          Err(IoError::new(ErrorKind::WouldBlock, "Need more data"))
        };
      }

      let (front, back) = s.data.as_slices();
      let to_copy = buf.len().min(front.len() + back.len());
      let front_copy = to_copy.min(front.len());

      buf[..front_copy].copy_from_slice(&front[..front_copy]);
      if front_copy < to_copy {
        buf[front_copy..to_copy].copy_from_slice(&back[..to_copy - front_copy]);
      }

      s.data.drain(..to_copy);
      Ok(to_copy)
    } else {
      let available = s.data.len().saturating_sub(s.probe_cursor);
      if available == 0 {
        return if s.eos {
          Ok(0)
        } else {
          Err(IoError::new(ErrorKind::WouldBlock, "Need more data"))
        };
      }

      let to_copy = buf.len().min(available);
      let copied = Self::copy_from_deque_at(&s.data, s.probe_cursor, &mut buf[..to_copy]);
      s.probe_cursor += copied;
      Ok(copied)
    }
  }
}

impl Seek for StreamingSource {
  fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
    Err(IoError::new(ErrorKind::Unsupported, "Seek not supported"))
  }
}

impl MediaSource for StreamingSource {
  fn is_seekable(&self) -> bool {
    false
  }
  fn byte_len(&self) -> Option<u64> {
    None
  }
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

  input_accumulator: PlanarDeque,
  resampler_in: PlanarF32,
  final_output_buffer: Vec<i16>,
}

#[napi]
impl SymphoniaDecoder {
  #[napi(constructor)]
  pub fn new() -> Self {
    let target_channels = 2usize;

    Self {
      buffer: SharedBuffer::new(),
      format_reader: None,
      decoder: None,
      track_id: None,
      is_probed: false,

      target_rate: 48_000,
      target_channels,
      resampler: None,

      input_accumulator: (0..target_channels).map(|_| VecDeque::with_capacity(2048)).collect(),
      resampler_in: (0..target_channels).map(|_| Vec::with_capacity(2048)).collect(),
      final_output_buffer: Vec::with_capacity(4096),
    }
  }

  #[napi]
  pub fn push(&mut self, chunk: Buffer) -> Result<()> {
    self.buffer.push(chunk.as_ref());
    Ok(())
  }

  #[napi]
  pub fn close_input(&mut self) -> Result<()> {
    self.buffer.close();
    Ok(())
  }

  #[napi(getter)]
  pub fn buffered_bytes(&self) -> u32 {
    self.buffer.available_bytes() as u32
  }

  #[napi]
  pub fn initialize(&mut self, codec_registry_hint: Option<String>) -> Result<bool> {
    if self.is_probed {
      return Ok(true);
    }
    if self.buffer.available_bytes() < PROBE_THRESHOLD {
      return Ok(false);
    }

    self.buffer.start_probe_mode();

    let mss = MediaSourceStream::new(
      Box::new(StreamingSource {
        buffer: self.buffer.clone(),
      }),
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
      &FormatOptions {
        enable_gapless: true,
        ..Default::default()
      },
      &MetadataOptions::default(),
    ) {
      Ok(probed) => {
        let reader = probed.format;
        let track_info = reader
          .tracks()
          .iter()
          .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
          .map(|t| (t.id, t.codec_params.clone()));

        let Some((id, params)) = track_info else {
          self.buffer.reset_probe_cursor();
          return Err(Error::from_reason("No audio track found"));
        };

        let decoder = symphonia::default::get_codecs()
          .make(&params, &DecoderOptions { verify: false })
          .map_err(|e| Error::from_reason(e.to_string()))?;

        let source_rate = params.sample_rate.unwrap_or(self.target_rate);
        if source_rate != self.target_rate {
          let p = SincInterpolationParameters {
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
            p,
            chunk_size,
            self.target_channels,
          )
          .map_err(|e| Error::from_reason(format!("Failed to create resampler: {e}")))?;

          self.resampler = Some(resampler);
        }

        self.buffer.commit_probe();

        _functions::ensure_planar_deque_len(&mut self.input_accumulator, self.target_channels, 2048);
        _functions::ensure_planar_vec_len(&mut self.resampler_in, self.target_channels, 2048);

        self.track_id = Some(id);
        self.decoder = Some(decoder);
        self.format_reader = Some(reader);
        self.is_probed = true;
        Ok(true)
      }

      Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::WouldBlock => {
        self.buffer.reset_probe_cursor();
        Ok(false)
      }

      Err(e) => {
        self.buffer.reset_probe_cursor();
        Err(Error::from_reason(format!("Probe failed: {e}")))
      }
    }
  }

  #[napi]
  pub fn decode(&mut self) -> Result<Option<DecodeResult>> {
    if !self.is_probed {
      return Ok(None);
    }

    let Some(reader) = self.format_reader.as_mut() else {
      return Err(Error::from_reason("Decoder freed or not initialized"));
    };
    let Some(decoder) = self.decoder.as_mut() else {
      return Err(Error::from_reason("Decoder freed or not initialized"));
    };
    let Some(track_id) = self.track_id else {
      return Err(Error::from_reason("Decoder freed or not initialized"));
    };

    self.final_output_buffer.clear();

    for _ in 0..MAX_DECODE_RETRIES {
      if let Some(resampler) = &mut self.resampler {
        while !self.input_accumulator.is_empty()
          && self.input_accumulator[0].len() >= resampler.input_frames_next()
        {
          let frames_needed = resampler.input_frames_next();
          if frames_needed == 0 {
            break;
          }

          for ch in 0..self.target_channels {
            self.resampler_in[ch].clear();
            self.resampler_in[ch].extend(self.input_accumulator[ch].drain(..frames_needed));
          }

          match resampler.process(&self.resampler_in, None) {
            Ok(waves_out) => {
              _functions::append_interleaved_i16_from_planar_f32(
                &waves_out,
                &mut self.final_output_buffer,
                self.target_channels,
              );
            }
            Err(e) => return Err(Error::from_reason(format!("Resampling failed: {e}"))),
          }
        }
      }

      if !self.final_output_buffer.is_empty() {
        break;
      }

      match reader.next_packet() {
        Ok(packet) => {
          if packet.track_id() != track_id {
            continue;
          }

          match decoder.decode(&packet) {
            Ok(decoded) => {
              if self.resampler.is_none() {
                _functions::append_interleaved_i16_from_decoded(
                  &decoded,
                  &mut self.final_output_buffer,
                  self.target_channels,
                );
                break;
              }

              _functions::push_decoded_as_planar_f32(
                &decoded,
                &mut self.input_accumulator,
                self.target_channels,
              );
            }

            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(Error::from_reason(format!("Decode failed: {e}"))),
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
    self.buffer.clear_data_preserve_mode();

    for ch in &mut self.input_accumulator {
      ch.clear();
    }
    for ch in &mut self.resampler_in {
      ch.clear();
    }

    self.final_output_buffer.clear();
    Ok(())
  }

  #[napi]
  pub fn free(&mut self) {
    self.format_reader = None;
    self.decoder = None;
    self.resampler = None;
    self.track_id = None;
    self.is_probed = false;

    for ch in &mut self.input_accumulator {
      ch.clear();
    }
    for ch in &mut self.resampler_in {
      ch.clear();
    }

    self.final_output_buffer.clear();
    self.final_output_buffer.shrink_to_fit();
  }

  #[napi(getter)]
  pub fn is_probed(&self) -> bool {
    self.is_probed
  }
}
