/// Random-access byte source abstraction supporting both WASM host streaming
/// (`sb_host::read_target_file`) and in-memory slices for native unit tests.
pub trait ByteSource {
    /// Total length of the source in bytes.
    fn len(&self) -> u64;

    /// Returns true if the source has zero length.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads exactly `dst.len()` bytes starting at `offset`.
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), String>;
}

/// In-memory `ByteSource` backed by a byte slice (used in tests and native tooling).
pub struct SliceSource<'a>(pub &'a [u8]);

impl<'a> ByteSource for SliceSource<'a> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        let start = usize::try_from(offset)
            .map_err(|_| format!("offset {offset} exceeds addressable memory"))?;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| "read range overflow".to_string())?;
        if end > self.0.len() {
            return Err(format!(
                "unexpected EOF reading {} bytes at offset 0x{offset:X} (file size {})",
                dst.len(),
                self.0.len()
            ));
        }
        dst.copy_from_slice(&self.0[start..end]);
        Ok(())
    }
}

/// Reads `N` bytes at `offset` from a `ByteSource`.
pub fn read_array<const N: usize>(src: &dyn ByteSource, offset: u64) -> Result<[u8; N], String> {
    let mut buf = [0u8; N];
    src.read_exact_at(offset, &mut buf)?;
    Ok(buf)
}

#[inline]
pub fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_u16_be(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_i16_be(buf: &[u8], off: usize) -> i16 {
    i16::from_be_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_u24_be(buf: &[u8], off: usize) -> u32 {
    ((buf[off] as u32) << 16) | ((buf[off + 1] as u32) << 8) | (buf[off + 2] as u32)
}

#[inline]
pub fn read_s24_be(buf: &[u8], off: usize) -> i32 {
    let raw = read_u24_be(buf, off);
    if (raw & 0x0080_0000) != 0 {
        (raw | 0xFF00_0000) as i32
    } else {
        raw as i32
    }
}

#[inline]
pub fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_u32_be(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_f32_be(buf: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_be(buf, off))
}

/// Reads a NUL-terminated fixed-size ASCII/UTF-8 field and trims whitespace.
pub fn read_cstr_trimmed(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

/// Formats a MIDI note number (`0..=127`) as a readable note name (e.g. `60` -> `"C4"`).
pub fn midi_note_name(note: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let pc = (note % 12) as usize;
    let octave = (note as i32 / 12) - 1;
    format!("{}{}", NAMES[pc], octave)
}
