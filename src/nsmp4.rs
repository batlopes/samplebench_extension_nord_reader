use std::collections::HashMap;

use crate::checksum::{crc16_ccitt_stream, crc32_stream};
use crate::ir::{
    deduplicate_sample_names, BankOutput, Instrument, Layer, LoopType, SampleMeta, TriggerMode,
    Zone,
};
use crate::reader::{
    midi_note_name, read_array, read_cstr_trimmed, read_f32_be, read_s24_be, read_u16_be,
    read_u16_le, read_u24_be, read_u32_be, read_u32_le, ByteSource,
};

const NSMP_PAYLOAD_BASE: u64 = 0x2C;
const NSMP_FIRST_CHUNK: u64 = 0x3C;
const NWS_PAYLOAD_BASE: u64 = 0x18;
const NWS_FIRST_CHUNK: u64 = 0x21;
const NSMP_MAP_V21_MIN_SIZE: usize = 0x526;
const NSMP_MAP_V3_MIN_SIZE: usize = 0x307;
const NWS_MAP_V9_MIN_SIZE: usize = 0x312;
const NSMP_STK_DESC_V10_SIZE: usize = 0x3D;
const NSMP_STK_DESC_V11_SIZE: usize = 0x42;
const NWS_STK_DESC_V8_SIZE: usize = 0x36;
const NSMP_MAX_SAMPLE_FRAMES: u32 = 0x0100_0000;
const MAX_HOST_PCM_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NsmpVersion {
    V3,
    V4,
}

#[derive(Debug, Clone)]
struct NsmpVelEntry {
    sample_id: u32,
    vel_min: u8,
    vel_max: u8,
}

#[derive(Debug, Clone)]
struct NsmpZone {
    root_key: u8,
    note_lo: u8,
    note_hi: u8,
    entries: Vec<NsmpVelEntry>,
}

#[derive(Debug, Clone)]
struct NsmpMap {
    inst_gain: f64,
    inst_tuning_cents: i32,
    note_gain_raw: [u32; 128],
    note_tuning_cents: [i32; 128],
    zones: Vec<NsmpZone>,
}

#[derive(Debug, Clone)]
struct NsmpStk {
    id: u32,
    root_key: u8,
    sample_rate: u32,
    channels: usize,
    audio_start: u64,
    loop_end: u64,
    gain_db: f32,
    total_frames: u32,
    loop_enabled: bool,
    loop_start_frame: u32,
}

/// Reads a `.nsmp` (v2/NWS), `.nsmp3`, or `.nsmp4` file into SampleBench's `BankOutput`.
pub fn read_nsmp(src: &dyn ByteSource) -> Result<BankOutput, String> {
    read_nsmp_with_name(src, None)
}

/// Reads a `.nsmp` (v2/NWS), `.nsmp3`, or `.nsmp4` file with an optional fallback instrument name.
pub fn read_nsmp_with_name(
    src: &dyn ByteSource,
    fallback_name: Option<&str>,
) -> Result<BankOutput, String> {
    let file_size = src.len();
    if file_size < NWS_FIRST_CHUNK + 2 {
        return Err("File is shorter than the NSMP header".to_string());
    }

    let cbin = read_array::<0x18>(src, 0)?;
    if &cbin[0..4] != b"CBIN" || &cbin[8..12] != b"nsmp" {
        return Err("Expected a CBIN .nsmp/.nsmp3/.nsmp4 file".to_string());
    }

    let container_version = read_u32_le(&cbin, 0x04);
    let file_version = read_u32_le(&cbin, 0x14);
    let (payload_base, payload_end) = match container_version {
        0 => {
            let payload_tag = read_array::<4>(src, NWS_PAYLOAD_BASE)?;
            if &payload_tag == b"NWS\0" {
                return read_nsmp_v2_nws(src, fallback_name);
            }
            if &payload_tag != b"NSMP" {
                return Err(
                    "Unsupported CBIN v0 nsmp payload (expected NWS\\0 or NSMP)".to_string()
                );
            }
            let file_major = file_version / 100;
            if file_major != 3 && file_major != 4 {
                return Err(format!(
                    "Unsupported NSMP file version {file_version} (only .nsmp3 and .nsmp4 are supported)"
                ));
            }
            if file_size < NWS_PAYLOAD_BASE + 0x10 + 2 {
                return Err("File is shorter than the legacy NSMP header".to_string());
            }
            let trailer = read_array::<2>(src, file_size - 2)?;
            let expected_crc = read_u16_le(&trailer, 0);
            let actual_crc = crc16_ccitt_stream(src, 0, file_size - 2)?;
            if actual_crc != expected_crc {
                return Err(format!(
                    "Legacy NSMP CRC16 does not match its trailer (expected 0x{expected_crc:04X}, got 0x{actual_crc:04X})"
                ));
            }
            (NWS_PAYLOAD_BASE, file_size - 2)
        }
        1 => {
            if file_size < NSMP_FIRST_CHUNK {
                return Err("File is shorter than the NSMP header".to_string());
            }
            let file_major = file_version / 100;
            if file_major != 3 && file_major != 4 {
                return Err(format!(
                    "Unsupported NSMP file version {file_version} (only .nsmp3 and .nsmp4 are supported)"
                ));
            }
            let hdr_cbin = read_array::<0x2C>(src, 0)?;
            let expected_crc = read_u32_le(&hdr_cbin, 0x18);
            let actual_crc = crc32_stream(src, NSMP_PAYLOAD_BASE, file_size - NSMP_PAYLOAD_BASE)?;
            if actual_crc != expected_crc {
                return Err(format!(
                    "Payload CRC32 does not match the CBIN checksum (expected 0x{expected_crc:08X}, got 0x{actual_crc:08X})"
                ));
            }
            (NSMP_PAYLOAD_BASE, file_size)
        }
        other => {
            return Err(format!(
                "Unsupported NSMP container version {other} (expected 0 or 1)"
            ));
        }
    };

    let nsmp_hdr = read_array::<0x10>(src, payload_base)?;
    if &nsmp_hdr[0x00..0x04] != b"NSMP" {
        return Err("Missing NSMP payload magic".to_string());
    }
    let payload_version_x10 = read_u32_be(&nsmp_hdr, 0x04);
    let nsmp_ver = match payload_version_x10 {
        30 => NsmpVersion::V3,
        40 if container_version == 1 => NsmpVersion::V4,
        other => {
            return Err(format!(
                "Unsupported NSMP payload version {other} (expected 30 for .nsmp3 or 40 for .nsmp4)"
            ));
        }
    };
    let header_data_len = read_u32_be(&nsmp_hdr, 0x08);
    if header_data_len != 4 {
        return Err(format!(
            "Unsupported NSMP header data length {header_data_len} (expected 4)"
        ));
    }
    let field38 = read_u16_be(&nsmp_hdr, 0x0C);
    if field38 != 2 {
        return Err(format!(
            "Unsupported NSMP header field38 {field38} (expected 2)"
        ));
    }

    let mut inst_name = String::new();
    let mut inst_tag = String::new();
    let mut parsed_map: Option<NsmpMap> = None;
    let mut stks: Vec<NsmpStk> = Vec::new();

    let mut pos = payload_base + 0x10;
    while pos < payload_end {
        if payload_end - pos < 12 {
            return Err(format!("Truncated chunk header at offset 0x{pos:X}"));
        }
        let chdr = read_array::<12>(src, pos)?;
        let tag = [chdr[0], chdr[1], chdr[2], chdr[3]];
        let version = read_u32_be(&chdr, 4);
        let length = read_u32_be(&chdr, 8) as u64;
        let data_offset = pos + 12;
        let next_pos = data_offset
            .checked_add(length)
            .ok_or_else(|| "Chunk length overflow".to_string())?;
        if next_pos > payload_end {
            return Err(format!("Chunk exceeds file at offset 0x{pos:X}"));
        }

        match &tag {
            b"\0hdr" => {
                if length >= 0x6C {
                    let mut buf = vec![0u8; length as usize];
                    src.read_exact_at(data_offset, &mut buf)?;
                    inst_name = read_cstr_trimmed(&buf[0x0A..0x2A]);
                    inst_tag = read_cstr_trimmed(&buf[0x4C..0x6C]);
                }
            }
            b"\0map" => {
                let mut buf = vec![0u8; length as usize];
                src.read_exact_at(data_offset, &mut buf)?;
                parsed_map = Some(match (nsmp_ver, version) {
                    (NsmpVersion::V4, 21) => {
                        if buf.len() < NSMP_MAP_V21_MIN_SIZE {
                            return Err("Truncated map v21 chunk".to_string());
                        }
                        parse_map_v21(&buf)?
                    }
                    (NsmpVersion::V3, 12) | (NsmpVersion::V3, 14) => {
                        if buf.len() < NSMP_MAP_V3_MIN_SIZE {
                            return Err(format!("Truncated map v{version} chunk"));
                        }
                        parse_map_v3(&buf, version)?
                    }
                    _ => {
                        return Err(format!("Unsupported keyboard map version {version}"));
                    }
                });
            }
            b"\0stk" => {
                let valid_stk_ver = match nsmp_ver {
                    NsmpVersion::V4 => version == 11,
                    NsmpVersion::V3 => version == 10 || version == 11,
                };
                if !valid_stk_ver {
                    return Err(format!(
                        "Unsupported sample descriptor version {version}"
                    ));
                }
                let stk = parse_stk(src, payload_base, data_offset, length, version, nsmp_ver)?;
                stks.push(stk);
            }
            b"\0cat" | b"\0sty" | b"meta" => {
                // Auxiliary metadata chunks not needed for SampleBank IR
            }
            _ => {
                // Ignore unknown future chunks safely
            }
        }

        pos = next_pos;
    }

    let map = parsed_map.ok_or_else(|| "Missing map chunk in NSMP file".to_string())?;
    if stks.is_empty() {
        return Err("NSMP file contains no stk sample chunks".to_string());
    }

    let mut stk_by_id = HashMap::<u32, usize>::with_capacity(stks.len());
    let mut total_pcm_samples: usize = 0;

    for (idx, stk) in stks.iter().enumerate() {
        if stk_by_id.insert(stk.id, idx).is_some() {
            return Err(format!("Duplicate stk sample id {}", stk.id));
        }
        let samples_count = (stk.total_frames as usize)
            .checked_mul(stk.channels)
            .ok_or_else(|| "PCM sample count overflow".to_string())?;
        total_pcm_samples = total_pcm_samples
            .checked_add(samples_count)
            .ok_or_else(|| "Total PCM sample count overflow".to_string())?;
    }

    if (total_pcm_samples as u64) * 4 > MAX_HOST_PCM_BYTES {
        return Err(format!(
            "Decoded NSMP PCM ({} MiB) exceeds the 1 GiB SampleBench transfer limit",
            (total_pcm_samples as u64 * 4) / (1024 * 1024)
        ));
    }

    // Validate all zone references and root keys before decoding audio
    for z in &map.zones {
        for e in &z.entries {
            let &stk_idx = stk_by_id.get(&e.sample_id).ok_or_else(|| {
                format!("Zone references unknown sample_id {}", e.sample_id)
            })?;
            if stks[stk_idx].root_key != z.root_key {
                return Err(format!(
                    "Zone/sample root mismatch (zone {}, stk {})",
                    z.root_key, stks[stk_idx].root_key
                ));
            }
        }
    }

    let default_name = fallback_name.filter(|s| !s.is_empty()).unwrap_or(match nsmp_ver {
        NsmpVersion::V3 => "NSMP3",
        NsmpVersion::V4 => "NSMP4",
    });
    let display_name = match (inst_name.is_empty(), inst_tag.is_empty()) {
        (false, false) => format!("{inst_name} ({inst_tag})"),
        (false, true) => inst_name,
        (true, _) => default_name.to_string(),
    };

    // Pre-allocate exact PCM buffer
    let mut pcm = vec![0.0f32; total_pcm_samples];
    let mut samples = Vec::with_capacity(stks.len());
    let mut blk_buf = Vec::new();
    let mut pcm_cursor = 0usize;

    for stk in &stks {
        let frames_usize = stk.total_frames as usize;
        let rec_samples = frames_usize * stk.channels;
        let out_slice = &mut pcm[pcm_cursor..pcm_cursor + rec_samples];

        decode_nsmp_stk(src, stk, nsmp_ver, &mut blk_buf, out_slice)
            .map_err(|e| format!("NSMP sample id {}: {e}", stk.id))?;

        samples.push(SampleMeta {
            name: format!("{}_id{}", midi_note_name(stk.root_key), stk.id),
            sample_rate: stk.sample_rate,
            bit_depth: 16,
            num_channels: stk.channels,
            num_frames: stk.total_frames,
            root_key: stk.root_key,
            fine_tune_cents: 0,
            sample_start: 0,
            sample_end: stk.total_frames,
            loop_enabled: stk.loop_enabled,
            loop_type: LoopType::Forward,
            loop_start: if stk.loop_enabled { stk.loop_start_frame } else { 0 },
            loop_end: stk.total_frames,
            xfade_length: 0,
            pcm_offset_samples: pcm_cursor,
            pcm_len_samples: rec_samples,
        });

        pcm_cursor += rec_samples;
    }

    deduplicate_sample_names(&mut samples);

    struct PendingZone {
        key_low: u8,
        key_high: u8,
        vel_low: u8,
        vel_high: u8,
        root_key: u8,
        fine_tune_cents: i16,
        total_db: f64,
        sample_id: usize,
    }

    // Build zones, splitting by note gain/tuning if a zone varies across its key range
    let inst_gain_db = linear_to_db(map.inst_gain);
    let mut pending_zones: Vec<PendingZone> = Vec::new();
    let mut max_total_gain_db = f64::NEG_INFINITY;

    for z in &map.zones {
        for e in &z.entries {
            let stk_idx = stk_by_id[&e.sample_id];
            let stk_gain_db = stks[stk_idx].gain_db as f64;

            let mut k = z.note_lo;
            while k <= z.note_hi {
                let ng = map.note_gain_raw[k as usize];
                let nt = map.note_tuning_cents[k as usize];
                let sub_lo = k;
                while k < z.note_hi
                    && map.note_gain_raw[(k + 1) as usize] == ng
                    && map.note_tuning_cents[(k + 1) as usize] == nt
                {
                    k += 1;
                }
                let sub_hi = k;

                let note_gain_lin = (ng as f64) / 1_048_576.0;
                let total_db = inst_gain_db + linear_to_db(note_gain_lin) + stk_gain_db;
                if total_db > max_total_gain_db {
                    max_total_gain_db = total_db;
                }

                let fine_tune = nt.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                pending_zones.push(PendingZone {
                    key_low: sub_lo,
                    key_high: sub_hi,
                    vel_low: e.vel_min,
                    vel_high: e.vel_max,
                    root_key: z.root_key,
                    fine_tune_cents: fine_tune,
                    total_db,
                    sample_id: stk_idx,
                });

                if k == 127 {
                    break;
                }
                k += 1;
            }
        }
    }

    if !max_total_gain_db.is_finite() {
        max_total_gain_db = 0.0;
    }

    let mut main_layer = Layer::new("Main", TriggerMode::Attack);
    for pz in pending_zones {
        let attenuation_db = if pz.total_db.is_finite() {
            ((max_total_gain_db - pz.total_db) as f32).max(0.0)
        } else {
            144.0
        };
        main_layer.zones.push(Zone {
            key_low: pz.key_low,
            key_high: pz.key_high,
            vel_low: pz.vel_low,
            vel_high: pz.vel_high,
            root_key: Some(pz.root_key),
            fine_tune_cents: pz.fine_tune_cents,
            attenuation_db,
            pan: 0.0,
            sample_id: pz.sample_id,
            articulation: None,
        });
    }

    let mut inst = Instrument::new(0, display_name.clone());
    inst.gain_db = max_total_gain_db as f32;
    inst.transpose_semitones = (map.inst_tuning_cents / 100).clamp(-128, 127) as i8;
    inst.fine_tune_cents = (map.inst_tuning_cents % 100) as i16;
    inst.layers.push(main_layer);

    let bank = BankOutput {
        name: display_name,
        instruments: vec![inst],
        samples,
        pcm,
    };
    bank.validate()?;
    Ok(bank)
}

/// Alias preserved for callers importing `read_nsmp4`.
pub fn read_nsmp4(src: &dyn ByteSource) -> Result<BankOutput, String> {
    read_nsmp(src)
}

fn parse_map_header_and_notes(
    buf: &[u8],
    note_stride: usize,
) -> Result<(f64, i32, [u32; 128], [i32; 128]), String> {
    let gain_raw = read_u24_be(buf, 0x000);
    let inst_gain = (gain_raw as f64) / 1_048_576.0;
    if inst_gain > 16.0 {
        return Err(format!("Invalid instrument gain ({inst_gain})"));
    }

    let inst_tuning_cents = read_s24_be(buf, 0x003);
    if !(-12_000..=12_000).contains(&inst_tuning_cents) {
        return Err(format!(
            "Invalid instrument tuning ({inst_tuning_cents} cents)"
        ));
    }

    let mut note_gain_raw = [0u32; 128];
    let mut note_tuning_cents = [0i32; 128];
    for n in 0..128 {
        let off = 0x006 + n * note_stride;
        let ng = read_u24_be(buf, off);
        let nt = read_s24_be(buf, off + 3);
        let combined_tuning = inst_tuning_cents + nt;
        if !(-24_000..=24_000).contains(&combined_tuning) {
            return Err(format!(
                "Invalid note tuning for MIDI {n}: {combined_tuning}"
            ));
        }
        note_gain_raw[n] = ng;
        note_tuning_cents[n] = nt;
    }

    Ok((inst_gain, inst_tuning_cents, note_gain_raw, note_tuning_cents))
}

fn parse_zones_v14_v21(buf: &[u8], start_off: usize, zone_count: usize) -> Result<Vec<NsmpZone>, String> {
    let mut off = start_off;
    let mut zones = Vec::with_capacity(zone_count);
    for zi in 0..zone_count {
        if off + 8 > buf.len() {
            return Err(format!("Truncated zone header {zi} in map"));
        }
        let root_key = buf[off];
        let note_hi = buf[off + 1];
        let note_lo = buf[off + 2];
        let _mode = buf[off + 3];
        let entry_count = read_u32_be(buf, off + 4) as usize;
        off += 8;

        if root_key >= 128 || note_hi >= 128 || note_lo > note_hi {
            return Err(format!(
                "Invalid zone {zi} key range ({note_lo}..={note_hi}, root {root_key})"
            ));
        }

        let entries_bytes = entry_count
            .checked_mul(8)
            .ok_or_else(|| "Zone entry count overflow".to_string())?;
        if off + entries_bytes > buf.len() {
            return Err(format!("Truncated velocity entries in zone {zi}"));
        }

        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let sample_id = read_u32_be(buf, off);
            let vel_min = buf[off + 6];
            let vel_max = buf[off + 7];
            off += 8;

            if vel_min > vel_max || vel_max >= 128 {
                return Err(format!(
                    "Invalid velocity range {vel_min}..={vel_max} in zone {zi}"
                ));
            }
            entries.push(NsmpVelEntry {
                sample_id,
                vel_min,
                vel_max,
            });
        }

        zones.push(NsmpZone {
            root_key,
            note_lo,
            note_hi,
            entries,
        });
    }
    Ok(zones)
}

fn parse_map_v21(buf: &[u8]) -> Result<NsmpMap, String> {
    let (inst_gain, inst_tuning_cents, note_gain_raw, note_tuning_cents) =
        parse_map_header_and_notes(buf, 10)?;

    let zone_count = read_u16_be(buf, 0x524) as usize;
    if zone_count == 0 || zone_count > 128 {
        return Err(format!("Invalid map zone_count: {zone_count}"));
    }

    let zones = parse_zones_v14_v21(buf, 0x526, zone_count)?;
    Ok(NsmpMap {
        inst_gain,
        inst_tuning_cents,
        note_gain_raw,
        note_tuning_cents,
        zones,
    })
}

fn parse_map_v3(buf: &[u8], version: u32) -> Result<NsmpMap, String> {
    let (inst_gain, inst_tuning_cents, note_gain_raw, note_tuning_cents) =
        parse_map_header_and_notes(buf, 6)?;

    let zone_count = buf[0x306] as usize;
    if zone_count == 0 || zone_count > 128 {
        return Err(format!("Invalid map zone_count: {zone_count}"));
    }

    let zones = if version == 14 {
        parse_zones_v14_v21(buf, 0x307, zone_count)?
    } else {
        // map v12: 5-byte zone header + 6-byte entries; note_lo derived by sorting note_hi ascending
        let mut off = 0x307usize;
        let mut raw_zones = Vec::with_capacity(zone_count);
        for zi in 0..zone_count {
            if off + 5 > buf.len() {
                return Err(format!("Truncated legacy zone header {zi} in map v12"));
            }
            let root_key = buf[off];
            let note_hi = buf[off + 1];
            let _mode = buf[off + 2];
            let entry_count = read_u16_be(buf, off + 3) as usize;
            off += 5;

            if root_key >= 128 || note_hi >= 128 {
                return Err(format!(
                    "Invalid legacy zone {zi} (note_hi {note_hi}, root {root_key})"
                ));
            }
            let entries_bytes = entry_count
                .checked_mul(6)
                .ok_or_else(|| "Zone entry count overflow".to_string())?;
            if off + entries_bytes > buf.len() {
                return Err(format!("Truncated legacy entries in zone {zi}"));
            }

            let mut entries = Vec::with_capacity(entry_count);
            for _ in 0..entry_count {
                let sample_id = read_u32_be(buf, off);
                off += 6;
                entries.push(NsmpVelEntry {
                    sample_id,
                    vel_min: 0,
                    vel_max: 127,
                });
            }

            raw_zones.push(NsmpZone {
                root_key,
                note_lo: 0,
                note_hi,
                entries,
            });
        }

        raw_zones.sort_by_key(|z| z.note_hi);
        let mut next_lo: u16 = 0;
        for z in &mut raw_zones {
            if (z.note_hi as u16) < next_lo {
                return Err("Overlapping legacy zones in map v12".to_string());
            }
            z.note_lo = next_lo as u8;
            next_lo = (z.note_hi as u16) + 1;
        }
        raw_zones
    };

    Ok(NsmpMap {
        inst_gain,
        inst_tuning_cents,
        note_gain_raw,
        note_tuning_cents,
        zones,
    })
}

fn parse_stk(
    src: &dyn ByteSource,
    payload_base: u64,
    data_offset: u64,
    length: u64,
    stk_version: u32,
    nsmp_ver: NsmpVersion,
) -> Result<NsmpStk, String> {
    let desc_size = if stk_version == 10 {
        NSMP_STK_DESC_V10_SIZE
    } else {
        NSMP_STK_DESC_V11_SIZE
    };
    if (length as usize) < desc_size + 4 {
        return Err("Truncated sample descriptor in stk chunk".to_string());
    }

    let mut desc = [0u8; NSMP_STK_DESC_V11_SIZE];
    src.read_exact_at(data_offset, &mut desc[..desc_size])?;

    let id = read_u32_be(&desc, 0x00);
    let root_key_u16 = read_u16_be(&desc, 0x04);
    let sample_rate = read_u16_be(&desc, 0x06) as u32;
    let channels = desc[0x08] as usize;

    if root_key_u16 >= 128 || sample_rate <= 7999 {
        return Err(format!(
            "Invalid root key ({root_key_u16}) or sample rate ({sample_rate}) in stk {id}"
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(format!("Unsupported channel count ({channels}) in stk {id}"));
    }

    let start_word = read_u32_be(&desc, 0x12) as u64;
    let loop_start_word = read_u32_be(&desc, 0x24) as u64;
    let loop_end_word = read_u32_be(&desc, 0x2D) as u64;

    let audio_start = payload_base + start_word * 4;
    let loop_start = payload_base + loop_start_word * 4;
    let loop_end = payload_base + loop_end_word * 4;

    if data_offset + desc_size as u64 > audio_start {
        return Err(format!("Truncated sample descriptor in stk {id}"));
    }
    if audio_start >= loop_end {
        return Err(format!(
            "Empty or invalid audio bounds in stk {id} (audio_start=0x{audio_start:X}, loop_end=0x{loop_end:X})"
        ));
    }
    if data_offset + length != loop_end + 4 {
        return Err(format!("Invalid sample extent in stk {id}"));
    }

    let loop_opt = if loop_start_word == 0 || loop_start == loop_end || loop_start_word == u32::MAX as u64 {
        None
    } else if audio_start <= loop_start && loop_start < loop_end {
        Some(loop_start)
    } else {
        return Err(format!(
            "Invalid loop bounds in stk {id} (audio_start=0x{audio_start:X}, loop_start=0x{loop_start:X}, loop_end=0x{loop_end:X}, chunk_end=0x{:X})",
            data_offset + length
        ));
    };

    let marker_bytes = read_array::<4>(src, loop_end)?;
    let marker = read_u32_be(&marker_bytes, 0);
    if (marker.wrapping_sub(0x0080_0020)) & 0xFFFF_FFDF != 0 {
        return Err(format!(
            "Missing end marker in stk {id} (got 0x{marker:08X})"
        ));
    }

    let gain_db = if stk_version >= 11 {
        let g = read_f32_be(&desc, 0x39);
        if !g.is_finite() || !(-120.0..=48.0).contains(&g) {
            return Err(format!("Invalid sample gain ({g} dB) in stk {id}"));
        }
        g
    } else {
        0.0
    };

    // Lightweight pass over block headers to compute total_frames and loop_start_frame
    let (total_frames, loop_start_frame) =
        scan_nsmp_blocks(src, audio_start, loop_opt, loop_end, channels, nsmp_ver)?;

    Ok(NsmpStk {
        id,
        root_key: root_key_u16 as u8,
        sample_rate,
        channels,
        audio_start,
        loop_end,
        gain_db,
        total_frames,
        loop_enabled: loop_opt.is_some(),
        loop_start_frame,
    })
}

fn parse_block_header(
    hdr: u32,
    channels: usize,
    nsmp_ver: NsmpVersion,
) -> Result<(u32, u32, u32, u64), String> {
    if (hdr >> 24) != 0 {
        return Err(format!(
            "Unsupported audio block flags (0x{:02X})",
            hdr >> 24
        ));
    }
    let width_code = (hdr >> 19) & 0x0F;
    let bit_width = if width_code == 0 { 0 } else { width_code + 1 };
    let predictor = (hdr >> 14) & 0x0F;
    if predictor > 4 {
        return Err(format!("Unsupported predictor order {predictor}"));
    }
    let sample_count = hdr & 0x3FFF;
    if sample_count == 0 || !(sample_count as usize).is_multiple_of(channels) {
        return Err(format!(
            "Invalid block frame count (sample_count={sample_count}, channels={channels})"
        ));
    }
    let frames = sample_count / (channels as u32);
    let block_size = match nsmp_ver {
        NsmpVersion::V4 => {
            let words_per_ch = ((frames as u64) * (bit_width as u64)).div_ceil(32);
            4 + words_per_ch * (channels as u64) * 4
        }
        NsmpVersion::V3 => {
            let total_words = ((sample_count as u64) * (bit_width as u64)).div_ceil(32);
            4 + total_words * 4
        }
    };
    Ok((bit_width, predictor, frames, block_size))
}

fn scan_nsmp_blocks(
    src: &dyn ByteSource,
    audio_start: u64,
    loop_start: Option<u64>,
    loop_end: u64,
    channels: usize,
    nsmp_ver: NsmpVersion,
) -> Result<(u32, u32), String> {
    let mut pos = audio_start;
    let mut total_frames: u32 = 0;
    let mut loop_start_frame: Option<u32> = None;

    while pos < loop_end {
        if loop_start == Some(pos) {
            loop_start_frame = Some(total_frames);
        }
        if loop_end - pos < 4 {
            return Err("Truncated audio block header".to_string());
        }
        let hdr_bytes = read_array::<4>(src, pos)?;
        let hdr = read_u32_be(&hdr_bytes, 0);
        let (_bit_width, _predictor, frames, block_size) =
            parse_block_header(hdr, channels, nsmp_ver)?;

        if pos + block_size > loop_end {
            return Err("Truncated compressed audio block".to_string());
        }

        total_frames = total_frames
            .checked_add(frames)
            .ok_or_else(|| "Frame count overflow".to_string())?;
        if total_frames > NSMP_MAX_SAMPLE_FRAMES {
            return Err("Sample exceeds decoded frame limit".to_string());
        }

        pos += block_size;
    }

    if pos != loop_end {
        return Err("Audio blocks do not cover exact sample extent".to_string());
    }
    let loop_frame = match loop_start {
        Some(_) => {
            loop_start_frame.ok_or_else(|| "Loop marker is not on an audio block".to_string())?
        }
        None => 0,
    };

    Ok((total_frames, loop_frame))
}

#[inline]
fn apply_predictor(predictor: u32, residual: i32, h: &mut [i32; 4]) -> Result<i32, String> {
    let pred = match predictor {
        0 => 0,
        1 => h[3],
        2 => 2 * h[3] - h[2],
        3 => 3 * (h[3] - h[2]) + h[1],
        4 => 4 * h[3] - 6 * h[2] + 4 * h[1] - h[0],
        _ => unreachable!(),
    };
    let val = residual + pred;
    if !(i16::MIN as i32..=i16::MAX as i32).contains(&val) {
        return Err(format!(
            "NSMP: reconstructed PCM exceeds 16-bit range ({val})"
        ));
    }
    *h = [h[1], h[2], h[3], val];
    Ok(val)
}

fn decode_nsmp_stk(
    src: &dyn ByteSource,
    stk: &NsmpStk,
    nsmp_ver: NsmpVersion,
    blk_buf: &mut Vec<u8>,
    out_planar: &mut [f32],
) -> Result<(), String> {
    let channels = stk.channels;
    let total_frames = stk.total_frames as usize;
    let mut hist = [[0i32; 4]; 2];
    let mut pos = stk.audio_start;
    let mut frame_cursor = 0usize;

    while pos < stk.loop_end {
        let hdr_bytes = read_array::<4>(src, pos)?;
        let hdr = read_u32_be(&hdr_bytes, 0);
        let (bit_width, predictor, frames_u32, block_size_u64) =
            parse_block_header(hdr, channels, nsmp_ver)?;
        let frames = frames_u32 as usize;
        let block_size = block_size_u64 as usize;

        blk_buf.resize(block_size, 0);
        src.read_exact_at(pos, blk_buf)?;

        let mask = if bit_width > 0 {
            (1u64 << bit_width) - 1
        } else {
            0
        };
        let sign_bit = if bit_width > 0 {
            1u64 << (bit_width - 1)
        } else {
            0
        };

        match nsmp_ver {
            NsmpVersion::V4 => {
                for c in 0..channels {
                    let mut acc: u64 = 0;
                    let mut nbits: u32 = 0;
                    let mut word_idx: usize = 0;
                    let h = &mut hist[c];
                    let ch_out = &mut out_planar
                        [c * total_frames + frame_cursor..c * total_frames + frame_cursor + frames];

                    for slot in ch_out.iter_mut() {
                        let residual = if bit_width == 0 {
                            0i32
                        } else {
                            while nbits < bit_width {
                                let woff = 4 + c * 4 + word_idx * channels * 4;
                                let word = read_u32_be(blk_buf, woff) as u64;
                                word_idx += 1;
                                acc = (acc << 32) | word;
                                nbits += 32;
                            }
                            nbits -= bit_width;
                            let raw = (acc >> nbits) & mask;
                            if nbits == 0 {
                                acc = 0;
                            } else {
                                acc &= (1u64 << nbits) - 1;
                            }
                            if (raw & sign_bit) != 0 {
                                (raw | !mask) as i64 as i32
                            } else {
                                raw as i32
                            }
                        };

                        let val = apply_predictor(predictor, residual, h)?;
                        *slot = (val as f32) / 32768.0;
                    }
                }
            }
            NsmpVersion::V3 => {
                // Single MSB-first interleaved bitstream (frame -> channel), stride = 4 bytes
                let mut acc: u64 = 0;
                let mut nbits: u32 = 0;
                let mut word_idx: usize = 0;

                for f in 0..frames {
                    for (c, h) in hist.iter_mut().enumerate().take(channels) {
                        let residual = if bit_width == 0 {
                            0i32
                        } else {
                            while nbits < bit_width {
                                let woff = 4 + word_idx * 4;
                                let word = read_u32_be(blk_buf, woff) as u64;
                                word_idx += 1;
                                acc = (acc << 32) | word;
                                nbits += 32;
                            }
                            nbits -= bit_width;
                            let raw = (acc >> nbits) & mask;
                            if nbits == 0 {
                                acc = 0;
                            } else {
                                acc &= (1u64 << nbits) - 1;
                            }
                            if (raw & sign_bit) != 0 {
                                (raw | !mask) as i64 as i32
                            } else {
                                raw as i32
                            }
                        };

                        let val = apply_predictor(predictor, residual, h)?;
                        out_planar[c * total_frames + frame_cursor + f] = (val as f32) / 32768.0;
                    }
                }
            }
        }

        frame_cursor += frames;
        pos += block_size_u64;
    }

    if frame_cursor != total_frames {
        return Err(format!(
            "NSMP decoded frame count mismatch ({frame_cursor} != {total_frames})"
        ));
    }

    Ok(())
}

fn linear_to_db(gain: f64) -> f64 {
    if gain <= 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * gain.log10()
    }
}

// ---------------------------------------------------------------------------
// Legacy .nsmp v2 (CBIN v0 + NWS payload, 24-bit word addressing & codec)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct NwsZone {
    sample_id: u32,
    zone_gain_raw: u32,
    zone_tuning_cents: i32,
    note_lo: u8,
    note_hi: u8,
}

#[derive(Debug, Clone)]
struct NwsMap {
    inst_gain: f64,
    inst_tuning_cents: i32,
    note_gain_raw: [u32; 128],
    note_tuning_cents: [i32; 128],
    zones: Vec<NwsZone>,
}

fn read_nsmp_v2_nws(
    src: &dyn ByteSource,
    fallback_name: Option<&str>,
) -> Result<BankOutput, String> {
    let file_size = src.len();
    if file_size < NWS_FIRST_CHUNK + 2 {
        return Err("File is shorter than the NWS (.nsmp v2) header".to_string());
    }

    let trailer = read_array::<2>(src, file_size - 2)?;
    let expected_crc = read_u16_le(&trailer, 0);
    let actual_crc = crc16_ccitt_stream(src, 0, file_size - 2)?;
    if actual_crc != expected_crc {
        return Err(format!(
            "NSMP v2 CRC16 does not match its trailer (expected 0x{expected_crc:04X}, got 0x{actual_crc:04X})"
        ));
    }

    let nws_hdr = read_array::<9>(src, NWS_PAYLOAD_BASE)?;
    if &nws_hdr[0..4] != b"NWS\0" {
        return Err("Unsupported CBIN v0 nsmp payload (expected NWS\\0)".to_string());
    }

    let payload_end = file_size - 2;
    let mut parsed_map: Option<NwsMap> = None;
    let mut stks: Vec<NsmpStk> = Vec::new();

    let mut pos = NWS_FIRST_CHUNK;
    while pos < payload_end {
        if payload_end - pos < 9 {
            return Err(format!("Truncated NWS chunk header at offset 0x{pos:X}"));
        }
        let chdr = read_array::<9>(src, pos)?;
        let tag = [chdr[0], chdr[1], chdr[2]];
        let version = read_u16_be(&chdr, 3);
        let length = read_u32_be(&chdr, 5) as u64;
        let data_offset = pos + 9;
        let next_pos = data_offset
            .checked_add(length)
            .ok_or_else(|| "NWS chunk length overflow".to_string())?;
        if next_pos > payload_end {
            return Err(format!("NWS chunk exceeds payload at offset 0x{pos:X}"));
        }

        match &tag {
            b"map" => {
                if version != 9 {
                    return Err(format!(
                        "Unsupported NWS map version {version} (expected 9)"
                    ));
                }
                if (length as usize) < NWS_MAP_V9_MIN_SIZE {
                    return Err("Truncated NWS map v9 chunk".to_string());
                }
                let mut buf = vec![0u8; length as usize];
                src.read_exact_at(data_offset, &mut buf)?;
                parsed_map = Some(parse_nws_map_v9(&buf)?);
            }
            b"stk" => {
                if version != 8 {
                    return Err(format!(
                        "Unsupported NWS stk version {version} (expected 8)"
                    ));
                }
                let stk = parse_nws_stk_v8(src, data_offset, length)?;
                stks.push(stk);
            }
            b"hdr" | b"sty" => {
                // hdr v8 has no embedded string name; sty is auxiliary
            }
            _ => {}
        }

        pos = next_pos;
    }

    let map = parsed_map.ok_or_else(|| "Missing map chunk in NWS (.nsmp v2) file".to_string())?;
    if stks.is_empty() {
        return Err("NWS (.nsmp v2) file contains no stk sample chunks".to_string());
    }

    let mut stk_by_id = HashMap::<u32, usize>::with_capacity(stks.len());
    let mut total_pcm_samples: usize = 0;

    for (idx, stk) in stks.iter().enumerate() {
        if stk_by_id.insert(stk.id, idx).is_some() {
            return Err(format!("Duplicate NWS stk sample id {}", stk.id));
        }
        let samples_count = (stk.total_frames as usize)
            .checked_mul(stk.channels)
            .ok_or_else(|| "PCM sample count overflow".to_string())?;
        total_pcm_samples = total_pcm_samples
            .checked_add(samples_count)
            .ok_or_else(|| "Total PCM sample count overflow".to_string())?;
    }

    if (total_pcm_samples as u64) * 4 > MAX_HOST_PCM_BYTES {
        return Err(format!(
            "Decoded NWS PCM ({} MiB) exceeds the 1 GiB SampleBench transfer limit",
            (total_pcm_samples as u64 * 4) / (1024 * 1024)
        ));
    }

    for z in &map.zones {
        if !stk_by_id.contains_key(&z.sample_id) {
            return Err(format!(
                "NWS zone references unknown sample_id {}",
                z.sample_id
            ));
        }
    }

    let display_name = fallback_name
        .filter(|s| !s.is_empty())
        .unwrap_or("NSMP")
        .to_string();

    let mut pcm = vec![0.0f32; total_pcm_samples];
    let mut samples = Vec::with_capacity(stks.len());
    let mut blk_buf = Vec::new();
    let mut pcm_cursor = 0usize;

    for stk in &stks {
        let frames_usize = stk.total_frames as usize;
        let rec_samples = frames_usize * stk.channels;
        let out_slice = &mut pcm[pcm_cursor..pcm_cursor + rec_samples];

        decode_nws_stk(src, stk, &mut blk_buf, out_slice)
            .map_err(|e| format!("NWS sample id {}: {e}", stk.id))?;

        samples.push(SampleMeta {
            name: format!("{}_id{}", midi_note_name(stk.root_key), stk.id),
            sample_rate: stk.sample_rate,
            bit_depth: 16,
            num_channels: stk.channels,
            num_frames: stk.total_frames,
            root_key: stk.root_key,
            fine_tune_cents: 0,
            sample_start: 0,
            sample_end: stk.total_frames,
            loop_enabled: stk.loop_enabled,
            loop_type: LoopType::Forward,
            loop_start: if stk.loop_enabled { stk.loop_start_frame } else { 0 },
            loop_end: stk.total_frames,
            xfade_length: 0,
            pcm_offset_samples: pcm_cursor,
            pcm_len_samples: rec_samples,
        });

        pcm_cursor += rec_samples;
    }

    deduplicate_sample_names(&mut samples);

    struct PendingZone {
        key_low: u8,
        key_high: u8,
        root_key: u8,
        fine_tune_cents: i16,
        total_db: f64,
        sample_id: usize,
    }

    let inst_gain_db = linear_to_db(map.inst_gain);
    let mut pending_zones: Vec<PendingZone> = Vec::new();
    let mut max_total_gain_db = f64::NEG_INFINITY;

    for z in &map.zones {
        let stk_idx = stk_by_id[&z.sample_id];
        let root_key = stks[stk_idx].root_key;
        let zone_gain_db = linear_to_db((z.zone_gain_raw as f64) / 1_048_576.0);

        let mut k = z.note_lo;
        while k <= z.note_hi {
            let ng = map.note_gain_raw[k as usize];
            let nt = map.note_tuning_cents[k as usize];
            let sub_lo = k;
            while k < z.note_hi
                && map.note_gain_raw[(k + 1) as usize] == ng
                && map.note_tuning_cents[(k + 1) as usize] == nt
            {
                k += 1;
            }
            let sub_hi = k;

            let note_gain_db = linear_to_db((ng as f64) / 1_048_576.0);
            let total_db = inst_gain_db + zone_gain_db + note_gain_db;
            if total_db > max_total_gain_db {
                max_total_gain_db = total_db;
            }

            let fine_tune = (z.zone_tuning_cents + nt).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            pending_zones.push(PendingZone {
                key_low: sub_lo,
                key_high: sub_hi,
                root_key,
                fine_tune_cents: fine_tune,
                total_db,
                sample_id: stk_idx,
            });

            if k == 127 {
                break;
            }
            k += 1;
        }
    }

    if !max_total_gain_db.is_finite() {
        max_total_gain_db = 0.0;
    }

    let mut main_layer = Layer::new("Main", TriggerMode::Attack);
    for pz in pending_zones {
        let attenuation_db = if pz.total_db.is_finite() {
            ((max_total_gain_db - pz.total_db) as f32).max(0.0)
        } else {
            144.0
        };
        main_layer.zones.push(Zone {
            key_low: pz.key_low,
            key_high: pz.key_high,
            vel_low: 0,
            vel_high: 127,
            root_key: Some(pz.root_key),
            fine_tune_cents: pz.fine_tune_cents,
            attenuation_db,
            pan: 0.0,
            sample_id: pz.sample_id,
            articulation: None,
        });
    }

    let mut inst = Instrument::new(0, display_name.clone());
    inst.gain_db = max_total_gain_db as f32;
    inst.transpose_semitones = (map.inst_tuning_cents / 100).clamp(-128, 127) as i8;
    inst.fine_tune_cents = (map.inst_tuning_cents % 100) as i16;
    inst.layers.push(main_layer);

    let bank = BankOutput {
        name: display_name,
        instruments: vec![inst],
        samples,
        pcm,
    };
    bank.validate()?;
    Ok(bank)
}

fn parse_nws_map_v9(buf: &[u8]) -> Result<NwsMap, String> {
    let gain_raw = read_u24_be(buf, 0x000);
    let inst_gain = (gain_raw as f64) / 1_048_576.0;
    if inst_gain > 16.0 {
        return Err(format!("Invalid NWS instrument gain ({inst_gain})"));
    }

    let inst_tuning_cents = read_s24_be(buf, 0x003);
    if !(-12_000..=12_000).contains(&inst_tuning_cents) {
        return Err(format!(
            "Invalid NWS instrument tuning ({inst_tuning_cents} cents)"
        ));
    }

    let mut note_gain_raw = [0u32; 128];
    let mut note_tuning_cents = [0i32; 128];
    for n in 0..128 {
        let off = 0x00F + n * 6;
        note_gain_raw[n] = read_u24_be(buf, off);
        note_tuning_cents[n] = read_s24_be(buf, off + 3);
    }

    let zone_count = read_u24_be(buf, 0x30F) as usize;
    if zone_count == 0 || zone_count > 128 {
        return Err(format!("Invalid NWS zone_count: {zone_count}"));
    }

    let zones_end = 0x312usize
        .checked_add(zone_count * 12)
        .ok_or_else(|| "NWS zone table overflow".to_string())?;
    if zones_end > buf.len() {
        return Err("Truncated NWS zone table in map v9".to_string());
    }

    let mut zones = Vec::with_capacity(zone_count);
    for zi in 0..zone_count {
        let off = 0x312 + zi * 12;
        let sample_id = read_u24_be(buf, off);
        let zone_gain_raw = read_u24_be(buf, off + 3);
        let zone_tuning_cents = read_s24_be(buf, off + 6);
        let note_hi = buf[off + 9];
        if note_hi >= 128 {
            return Err(format!("Invalid NWS zone {zi} note_hi {note_hi}"));
        }
        zones.push(NwsZone {
            sample_id,
            zone_gain_raw,
            zone_tuning_cents,
            note_lo: 0,
            note_hi,
        });
    }

    zones.sort_by_key(|z| z.note_hi);
    let mut next_lo: u16 = 0;
    for z in &mut zones {
        if (z.note_hi as u16) < next_lo {
            return Err("Overlapping zones in NWS map v9".to_string());
        }
        z.note_lo = next_lo as u8;
        next_lo = (z.note_hi as u16) + 1;
    }

    Ok(NwsMap {
        inst_gain,
        inst_tuning_cents,
        note_gain_raw,
        note_tuning_cents,
        zones,
    })
}

fn parse_nws_stk_v8(src: &dyn ByteSource, data_offset: u64, length: u64) -> Result<NsmpStk, String> {
    if (length as usize) < NWS_STK_DESC_V8_SIZE + 3 {
        return Err("Truncated sample descriptor in NWS stk v8 chunk".to_string());
    }

    let desc = read_array::<NWS_STK_DESC_V8_SIZE>(src, data_offset)?;
    let id = read_u32_be(&desc, 0x00);
    let root_key_u16 = read_u16_be(&desc, 0x04);
    let sample_rate = read_u16_be(&desc, 0x06) as u32;
    let channels = desc[0x08] as usize;

    if root_key_u16 >= 128 || sample_rate <= 7999 {
        return Err(format!(
            "Invalid root key ({root_key_u16}) or sample rate ({sample_rate}) in NWS stk {id}"
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(format!(
            "Unsupported channel count ({channels}) in NWS stk {id}"
        ));
    }

    let start_word = read_u32_be(&desc, 0x12) as u64;
    let loop_start_word = read_u32_be(&desc, 0x24) as u64;
    let loop_end_word = read_u32_be(&desc, 0x2D) as u64;

    let audio_start = NWS_PAYLOAD_BASE + start_word * 3;
    let loop_start = NWS_PAYLOAD_BASE + loop_start_word * 3;
    let loop_end = NWS_PAYLOAD_BASE + loop_end_word * 3;

    if data_offset + NWS_STK_DESC_V8_SIZE as u64 > audio_start {
        return Err(format!("Truncated sample descriptor in NWS stk {id}"));
    }
    if audio_start >= loop_end {
        return Err(format!(
            "Empty or invalid audio bounds in NWS stk {id} (audio_start=0x{audio_start:X}, loop_end=0x{loop_end:X})"
        ));
    }
    if data_offset + length != loop_end + 3 {
        return Err(format!(
            "Invalid sample extent in NWS stk {id} (expected 0x{:X}, got 0x{:X})",
            loop_end + 3,
            data_offset + length
        ));
    }

    let loop_opt = if loop_start_word == 0 || loop_start == loop_end || loop_start_word == u32::MAX as u64 {
        None
    } else if audio_start <= loop_start && loop_start < loop_end {
        Some(loop_start)
    } else {
        return Err(format!(
            "Invalid loop bounds in NWS stk {id} (audio_start=0x{audio_start:X}, loop_start=0x{loop_start:X}, loop_end=0x{loop_end:X}, chunk_end=0x{:X})",
            data_offset + length
        ));
    };

    let marker_bytes = read_array::<3>(src, loop_end)?;
    let marker = read_u24_be(&marker_bytes, 0);
    if (marker & 0xFF_FF80) != 0x80_0000 {
        return Err(format!(
            "Missing end marker in NWS stk {id} (got 0x{marker:06X})"
        ));
    }

    let (total_frames, loop_start_frame) =
        scan_nws_blocks(src, audio_start, loop_opt, loop_end, channels)?;

    Ok(NsmpStk {
        id,
        root_key: root_key_u16 as u8,
        sample_rate,
        channels,
        audio_start,
        loop_end,
        gain_db: 0.0,
        total_frames,
        loop_enabled: loop_opt.is_some(),
        loop_start_frame,
    })
}

fn parse_nws_block_header(hdr: u32, channels: usize) -> Result<(u32, u32, u32, u64), String> {
    let width_code = (hdr >> 19) & 0x0F;
    let bit_width = if width_code == 0 { 0 } else { width_code + 1 };
    let predictor = (hdr >> 14) & 0x0F;
    if predictor > 4 {
        return Err(format!("Unsupported NWS predictor order {predictor}"));
    }
    let sample_count = hdr & 0x3FFF;
    if sample_count == 0 || !(sample_count as usize).is_multiple_of(channels) {
        return Err(format!(
            "Invalid NWS block frame count (sample_count={sample_count}, channels={channels})"
        ));
    }
    let frames = sample_count / (channels as u32);
    let total_words = ((sample_count as u64) * (bit_width as u64)).div_ceil(24);
    let block_size = 3 + total_words * 3;
    Ok((bit_width, predictor, frames, block_size))
}

fn scan_nws_blocks(
    src: &dyn ByteSource,
    audio_start: u64,
    loop_start: Option<u64>,
    loop_end: u64,
    channels: usize,
) -> Result<(u32, u32), String> {
    let mut pos = audio_start;
    let mut total_frames: u32 = 0;
    let mut loop_start_frame: Option<u32> = None;

    while pos < loop_end {
        if loop_start == Some(pos) {
            loop_start_frame = Some(total_frames);
        }
        if loop_end - pos < 3 {
            return Err("Truncated NWS audio block header".to_string());
        }
        let hdr_bytes = read_array::<3>(src, pos)?;
        let hdr = read_u24_be(&hdr_bytes, 0);
        let (_bit_width, _predictor, frames, block_size) = parse_nws_block_header(hdr, channels)?;

        if pos + block_size > loop_end {
            return Err("Truncated NWS compressed audio block".to_string());
        }

        total_frames = total_frames
            .checked_add(frames)
            .ok_or_else(|| "Frame count overflow".to_string())?;
        if total_frames > NSMP_MAX_SAMPLE_FRAMES {
            return Err("Sample exceeds decoded frame limit".to_string());
        }

        pos += block_size;
    }

    if pos != loop_end {
        return Err("NWS audio blocks do not cover exact sample extent".to_string());
    }
    let loop_frame = match loop_start {
        Some(_) => {
            loop_start_frame.ok_or_else(|| "NWS loop marker is not on an audio block".to_string())?
        }
        None => 0,
    };

    Ok((total_frames, loop_frame))
}

fn decode_nws_stk(
    src: &dyn ByteSource,
    stk: &NsmpStk,
    blk_buf: &mut Vec<u8>,
    out_planar: &mut [f32],
) -> Result<(), String> {
    let channels = stk.channels;
    let total_frames = stk.total_frames as usize;
    let mut hist = [[0i32; 4]; 2];
    let mut pos = stk.audio_start;
    let mut frame_cursor = 0usize;

    while pos < stk.loop_end {
        let hdr_bytes = read_array::<3>(src, pos)?;
        let hdr = read_u24_be(&hdr_bytes, 0);
        let (bit_width, predictor, frames_u32, block_size_u64) =
            parse_nws_block_header(hdr, channels)?;
        let frames = frames_u32 as usize;
        let block_size = block_size_u64 as usize;

        blk_buf.resize(block_size, 0);
        src.read_exact_at(pos, blk_buf)?;

        let mask = if bit_width > 0 {
            (1u64 << bit_width) - 1
        } else {
            0
        };
        let sign_bit = if bit_width > 0 {
            1u64 << (bit_width - 1)
        } else {
            0
        };

        let mut acc: u64 = 0;
        let mut nbits: u32 = 0;
        let mut word_idx: usize = 0;

        for f in 0..frames {
            for (c, h) in hist.iter_mut().enumerate().take(channels) {
                let residual = if bit_width == 0 {
                    0i32
                } else {
                    while nbits < bit_width {
                        let woff = 3 + word_idx * 3;
                        let word = read_u24_be(blk_buf, woff) as u64;
                        word_idx += 1;
                        acc = (acc << 24) | word;
                        nbits += 24;
                    }
                    nbits -= bit_width;
                    let raw = (acc >> nbits) & mask;
                    if nbits == 0 {
                        acc = 0;
                    } else {
                        acc &= (1u64 << nbits) - 1;
                    }
                    if (raw & sign_bit) != 0 {
                        (raw | !mask) as i64 as i32
                    } else {
                        raw as i32
                    }
                };

                let val = apply_predictor(predictor, residual, h)?;
                out_planar[c * total_frames + frame_cursor + f] = (val as f32) / 32768.0;
            }
        }

        frame_cursor += frames;
        pos += block_size_u64;
    }

    if frame_cursor != total_frames {
        return Err(format!(
            "NWS decoded frame count mismatch ({frame_cursor} != {total_frames})"
        ));
    }

    Ok(())
}
