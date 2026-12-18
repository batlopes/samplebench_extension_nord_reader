use crate::reader::ByteSource;

const STREAM_CHUNK_SIZE: usize = 64 * 1024;

/// Incremental IEEE CRC-32 (polynomial 0xEDB88320, same as `zlib.crc32`).
pub struct Crc32 {
    state: u32,
}

impl Crc32 {
    pub fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        self.state = crc;
    }

    pub fn finalize(self) -> u32 {
        !self.state
    }
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes IEEE CRC-32 over `[start .. start + len)` in streaming 64 KiB chunks.
pub fn crc32_stream(src: &dyn ByteSource, start: u64, len: u64) -> Result<u32, String> {
    let mut crc = Crc32::new();
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE.min(len as usize).max(1)];
    let mut pos = start;
    let mut remaining = len;

    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        src.read_exact_at(pos, &mut buf[..to_read])?;
        crc.update(&buf[..to_read]);
        pos += to_read as u64;
        remaining -= to_read as u64;
    }

    Ok(crc.finalize())
}

/// Incremental CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no xorout).
pub struct Crc16Ccitt {
    state: u16,
}

impl Crc16Ccitt {
    pub fn new() -> Self {
        Self { state: 0xFFFF }
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        for &byte in data {
            crc ^= (byte as u16) << 8;
            for _ in 0..8 {
                if (crc & 0x8000) != 0 {
                    crc = (crc << 1) ^ 0x1021;
                } else {
                    crc <<= 1;
                }
            }
        }
        self.state = crc;
    }

    pub fn finalize(self) -> u16 {
        self.state
    }
}

impl Default for Crc16Ccitt {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes CRC-16/CCITT-FALSE over `[start .. start + len)` in streaming 64 KiB chunks.
pub fn crc16_ccitt_stream(src: &dyn ByteSource, start: u64, len: u64) -> Result<u16, String> {
    let mut crc = Crc16Ccitt::new();
    let mut buf = vec![0u8; STREAM_CHUNK_SIZE.min(len as usize).max(1)];
    let mut pos = start;
    let mut remaining = len;

    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        src.read_exact_at(pos, &mut buf[..to_read])?;
        crc.update(&buf[..to_read]);
        pos += to_read as u64;
        remaining -= to_read as u64;
    }

    Ok(crc.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::SliceSource;

    #[test]
    fn crc32_standard_check_value() {
        let src = SliceSource(b"123456789");
        assert_eq!(crc32_stream(&src, 0, 9).unwrap(), 0xCBF4_3926);
    }

    #[test]
    fn crc16_ccitt_false_standard_check_value() {
        let src = SliceSource(b"123456789");
        assert_eq!(crc16_ccitt_stream(&src, 0, 9).unwrap(), 0x29B1);
    }
}
