pub mod checksum;
pub mod ir;
pub mod npno;
pub mod nsmp4;
pub mod reader;

use ir::BankOutput;
use reader::{read_array, ByteSource};

/// Auto-detects and decodes a Nord `.npno`, `.nsmp`, `.nsmp3`, or `.nsmp4` file from any `ByteSource`.
pub fn read_nord_file(src: &dyn ByteSource) -> Result<BankOutput, String> {
    read_nord_file_with_name(src, None)
}

/// Auto-detects and decodes a Nord file with an optional fallback instrument name
/// (e.g. extracted from the host's file path when the format has no embedded name,
/// such as `.nsmp` v2 / `NWS`).
pub fn read_nord_file_with_name(
    src: &dyn ByteSource,
    fallback_name: Option<&str>,
) -> Result<BankOutput, String> {
    if src.len() < 12 {
        return Err("File is too short to be a CBIN Nord file".to_string());
    }
    let header = read_array::<12>(src, 0)?;
    if &header[0..4] != b"CBIN" {
        return Err("Expected a CBIN container (.npno, .nsmp, .nsmp3, or .nsmp4)".to_string());
    }
    match &header[8..12] {
        b"npno" => npno::read_npno(src),
        b"nsmp" => nsmp4::read_nsmp_with_name(src, fallback_name),
        other => Err(format!(
            "Unsupported CBIN kind '{}'",
            String::from_utf8_lossy(other)
        )),
    }
}

/// Defensively extracts a filename stem (without directory or extension) from a
/// JSON request payload passed by the SampleBench host to `sb_read`.
pub fn extract_filename_stem_from_req(req_json: &str) -> Option<String> {
    for key in [
        "\"file_name\"",
        "\"filename\"",
        "\"target_path\"",
        "\"file_path\"",
        "\"path\"",
    ] {
        if let Some(raw_val) = extract_json_string_field(req_json, key) {
            let base = raw_val
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&raw_val)
                .trim();
            let stem = match base.rfind('.') {
                Some(dot) if dot > 0 => &base[..dot],
                _ => base,
            }
            .trim();
            if !stem.is_empty() {
                return Some(stem.to_string());
            }
        }
    }
    None
}

fn extract_json_string_field(json: &str, quoted_key: &str) -> Option<String> {
    let key_pos = json.find(quoted_key)?;
    let rest = &json[key_pos + quoted_key.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after_colon[1..].chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
mod wasm_abi {
    use super::*;
    use std::alloc::{alloc, dealloc, Layout};

    #[link(wasm_import_module = "sb_host")]
    extern "C" {
        fn set_error(ptr: i32, len: i32);
        fn target_file_size() -> i64;
        fn read_target_file(offset: i64, dst_ptr: i32, len: i32) -> i32;
        fn set_output_bank(meta_ptr: i32, meta_len: i32, pcm_ptr: i32, pcm_len: i32) -> i32;
    }

    struct HostFileSource {
        size: u64,
    }

    impl HostFileSource {
        fn open() -> Result<Self, String> {
            let size = unsafe { target_file_size() };
            if size < 0 {
                return Err("Host failed to report target file size".to_string());
            }
            Ok(Self { size: size as u64 })
        }
    }

    impl ByteSource for HostFileSource {
        fn len(&self) -> u64 {
            self.size
        }

        fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
            let end = offset
                .checked_add(dst.len() as u64)
                .ok_or_else(|| "Read offset overflow".to_string())?;
            if end > self.size {
                return Err(format!(
                    "Unexpected EOF reading {} bytes at offset 0x{offset:X} (size {})",
                    dst.len(),
                    self.size
                ));
            }
            let mut done = 0usize;
            while done < dst.len() {
                let remaining = dst.len() - done;
                let chunk = remaining.min(i32::MAX as usize) as i32;
                let n = unsafe {
                    read_target_file(
                        (offset + done as u64) as i64,
                        dst.as_mut_ptr().add(done) as i32,
                        chunk,
                    )
                };
                if n <= 0 {
                    return Err(format!(
                        "Host read_target_file failed at offset 0x{:X} (code {n})",
                        offset + done as u64
                    ));
                }
                done += n as usize;
            }
            Ok(())
        }
    }

    fn report_error(msg: &str) {
        unsafe {
            set_error(msg.as_ptr() as i32, msg.len() as i32);
        }
    }

    #[no_mangle]
    pub extern "C" fn sb_alloc(len: i32) -> i32 {
        if len <= 0 {
            return 0;
        }
        let Ok(layout) = Layout::from_size_align(len as usize, 8) else {
            return 0;
        };
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            0
        } else {
            ptr as i32
        }
    }

    #[no_mangle]
    pub extern "C" fn sb_dealloc(ptr: i32, len: i32) {
        if ptr == 0 || len <= 0 {
            return;
        }
        if let Ok(layout) = Layout::from_size_align(len as usize, 8) {
            unsafe {
                dealloc(ptr as *mut u8, layout);
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn sb_read(req_ptr: i32, req_len: i32) -> i32 {
        let fallback_name = if req_ptr != 0 && req_len > 0 {
            let req_slice =
                unsafe { std::slice::from_raw_parts(req_ptr as *const u8, req_len as usize) };
            std::str::from_utf8(req_slice)
                .ok()
                .and_then(extract_filename_stem_from_req)
        } else {
            None
        };

        let src = match HostFileSource::open() {
            Ok(s) => s,
            Err(e) => {
                report_error(&e);
                return 1;
            }
        };

        let bank = match read_nord_file_with_name(&src, fallback_name.as_deref()) {
            Ok(b) => b,
            Err(e) => {
                report_error(&e);
                return 1;
            }
        };

        let json = bank.to_interchange_json();
        let pcm_bytes = bank.pcm_le_bytes();
        let rc = unsafe {
            set_output_bank(
                json.as_ptr() as i32,
                json.len() as i32,
                pcm_bytes.as_ptr() as i32,
                pcm_bytes.len() as i32,
            )
        };
        if rc != 0 {
            report_error(&format!("Host rejected output bank (code {rc})"));
            return rc;
        }
        0
    }
}
