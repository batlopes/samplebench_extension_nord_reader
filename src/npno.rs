use crate::checksum::{crc16_ccitt_stream, crc32_stream};
use crate::ir::{
    deduplicate_sample_names, AhdsrEnvelope, Articulation, BankOutput, Instrument, Layer, LoopType,
    SampleMeta, TriggerMode, Zone,
};
use crate::reader::{
    midi_note_name, read_array, read_cstr_trimmed, read_i16_be, read_u16_be, read_u16_le,
    read_u32_be, read_u32_le, ByteSource,
};

const NPNO_SAMPLE_RATE: u32 = 44_100;
const NPNO_RECORD_SIZE: usize = 0x76;
const NPNO_META_SIZE: usize = 0x732;
const NPNO_OVERLAP_FRAMES: usize = 64;
const NPNO_MAX_RECORD_DECODED_BYTES: u64 = 64 * 1024 * 1024;
const MAX_HOST_PCM_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone)]
struct NpnoRecord {
    internal_root: u8,
    midi_root: u8,
    audio_offset: u32,
    flags: u8,
    floor: u32,
    frame_count: u32,
    block_count: u16,
    seeds: [[i32; 4]; 2],
    loop_start: u32,
    loop_length: u32,
    decay_coeff: u32,
}

/// Reads a `.npno` (Nord Piano Library) file into SampleBench's `BankOutput`.
pub fn read_npno(src: &dyn ByteSource) -> Result<BankOutput, String> {
    let file_size = src.len();
    if file_size < 0x2C {
        return Err("File is shorter than the NPNO container header".to_string());
    }

    let cbin = read_array::<0x2C>(src, 0)?;
    if &cbin[0..4] != b"CBIN" || &cbin[8..12] != b"npno" {
        return Err("Expected a CBIN .npno file".to_string());
    }

    let container_version = read_u32_le(&cbin, 0x04);
    let (payload_base, payload_end) = match container_version {
        1 => {
            let expected_crc = read_u32_le(&cbin, 0x18);
            let actual_crc = crc32_stream(src, 0x2C, file_size - 0x2C)?;
            if actual_crc != expected_crc {
                return Err(format!(
                    "Payload CRC32 does not match the CBIN checksum (expected 0x{expected_crc:08X}, got 0x{actual_crc:08X})"
                ));
            }
            (0x2Cu64, file_size)
        }
        0 => {
            if file_size < 0x18 + NPNO_META_SIZE as u64 + 2 {
                return Err("File is shorter than the legacy NPNO metadata header".to_string());
            }
            let trailer = read_array::<2>(src, file_size - 2)?;
            let expected_crc = read_u16_le(&trailer, 0);
            let actual_crc = crc16_ccitt_stream(src, 0, file_size - 2)?;
            if actual_crc != expected_crc {
                return Err(format!(
                    "Legacy file CRC16 does not match its trailer (expected 0x{expected_crc:04X}, got 0x{actual_crc:04X})"
                ));
            }
            (0x18u64, file_size - 2)
        }
        other => {
            return Err(format!("Unsupported NPNO container version: {other}"));
        }
    };

    if payload_end.saturating_sub(payload_base) < NPNO_META_SIZE as u64 {
        return Err("File is shorter than the NPNO metadata header".to_string());
    }

    let mut meta = vec![0u8; NPNO_META_SIZE];
    src.read_exact_at(payload_base, &mut meta)?;

    if &meta[0..4] != b"CNSP" {
        return Err("Unsupported NPNO sample payload (missing CNSP magic)".to_string());
    }

    let name_full = read_cstr_trimmed(&meta[0x1C..0x3C]);
    let name_short = read_cstr_trimmed(&meta[0x3C..0x5C]);
    let inst_name = if !name_short.is_empty() {
        name_short
    } else {
        let prefix = name_full
            .split('#')
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        if prefix.is_empty() {
            "NPNO".to_string()
        } else {
            prefix
        }
    };

    let mut key_root = [0xFFu8; 128];
    key_root.copy_from_slice(&meta[0x8C..0x10C]);

    let cnsp_version_copy = read_u16_be(&meta, 0x61C);
    let floor_scale: u32 = if cnsp_version_copy < 0x0464 { 5 } else { 1 };

    let channels = read_u16_be(&meta, 0x61E) as usize;
    if channels != 1 && channels != 2 {
        return Err(format!("Unsupported NPNO channel layout: {channels}"));
    }

    let record_count = read_u16_be(&meta, 0x620) as usize;
    if record_count == 0 {
        return Err("Sample table count is empty".to_string());
    }

    let mut key_record_counts = [0u16; 128];
    let mut sum_counts: usize = 0;
    for (k, slot) in key_record_counts.iter_mut().enumerate() {
        let c = read_u16_be(&meta, 0x622 + k * 2);
        *slot = c;
        sum_counts += c as usize;
    }
    if sum_counts != record_count {
        return Err(format!(
            "Per-key record counts do not sum to the sample count ({sum_counts} != {record_count})"
        ));
    }

    for &root in &key_root {
        if root == 0xFF {
            continue;
        }
        if root >= 128 || key_record_counts[root as usize] == 0 {
            return Err(format!(
                "Keyboard map references a missing root key ({root})"
            ));
        }
    }

    // Build reverse map: record index -> internal root key
    let mut record_roots = Vec::with_capacity(record_count);
    for (root, &count) in key_record_counts.iter().enumerate() {
        for _ in 0..count {
            record_roots.push(root as u8);
        }
    }

    let table_offset = payload_base + NPNO_META_SIZE as u64;
    let table_bytes = record_count
        .checked_mul(NPNO_RECORD_SIZE)
        .ok_or_else(|| "NPNO record table size overflow".to_string())?;
    if table_offset + table_bytes as u64 > payload_end {
        return Err("Sample table count exceeds the file".to_string());
    }

    let mut table_buf = vec![0u8; table_bytes];
    src.read_exact_at(table_offset, &mut table_buf)?;

    let stride = channels * 0x3FE;
    let mut records = Vec::with_capacity(record_count);
    let mut total_pcm_samples: usize = 0;

    for i in 0..record_count {
        let rec = &table_buf[i * NPNO_RECORD_SIZE..(i + 1) * NPNO_RECORD_SIZE];
        let audio_offset = read_u32_be(rec, 0x00);
        let flags = rec[0x04];
        let floor = (rec[0x05] as u32) * floor_scale;
        let frame_count = read_u32_be(rec, 0x06);
        let block_count = read_u16_be(rec, 0x0A);

        if frame_count == 0 {
            return Err(format!("NPNO record {i} has zero frames"));
        }
        let decoded_i16_bytes = (frame_count as u64) * (channels as u64) * 2;
        if decoded_i16_bytes > NPNO_MAX_RECORD_DECODED_BYTES {
            return Err(format!(
                "Record {i} exceeds the 64 MiB decoded-sample limit"
            ));
        }
        if block_count == 0 {
            return Err(format!("NPNO record {i} has zero blocks"));
        }

        let audio_start = payload_base
            .checked_add(audio_offset as u64)
            .ok_or_else(|| "NPNO audio offset overflow".to_string())?;
        let audio_bytes = (block_count as u64) * (stride as u64);
        if audio_start + audio_bytes > payload_end {
            return Err(format!("Compressed block is truncated in record {i}"));
        }

        let mut seeds = [[0i32; 4]; 2];
        for s in 0..4 {
            seeds[0][s] = read_i16_be(rec, 0x0C + s * 2) as i32;
            if channels == 2 {
                seeds[1][s] = read_i16_be(rec, 0x14 + s * 2) as i32;
            }
        }

        let loop_start = read_u32_be(rec, 0x1C);
        let loop_length = read_u32_be(rec, 0x20);
        let loop_end = loop_start
            .checked_add(loop_length)
            .ok_or_else(|| format!("Loop overflow in record {i}"))?;
        if loop_end > frame_count {
            return Err(format!(
                "Loop candidate exceeds the decoded frame count in record {i}"
            ));
        }

        let decay_coeff = read_u32_be(rec, 0x2E);
        let internal_root = record_roots[i];
        let midi_root = internal_root.saturating_add(4).min(127);

        let rec_samples = (frame_count as usize)
            .checked_mul(channels)
            .ok_or_else(|| "PCM sample count overflow".to_string())?;
        total_pcm_samples = total_pcm_samples
            .checked_add(rec_samples)
            .ok_or_else(|| "Total PCM sample count overflow".to_string())?;

        records.push(NpnoRecord {
            internal_root,
            midi_root,
            audio_offset,
            flags,
            floor,
            frame_count,
            block_count,
            seeds,
            loop_start,
            loop_length,
            decay_coeff,
        });
    }

    if (total_pcm_samples as u64) * 4 > MAX_HOST_PCM_BYTES {
        return Err(format!(
            "Decoded NPNO PCM ({} MiB) exceeds the 1 GiB SampleBench transfer limit",
            (total_pcm_samples as u64 * 4) / (1024 * 1024)
        ));
    }

    // Pre-allocate exact PCM buffer to avoid doubling spikes in WASM linear memory
    let mut pcm = vec![0.0f32; total_pcm_samples];
    let mut samples = Vec::with_capacity(record_count);
    let mut blk_buf = vec![0u8; stride];
    let mut prev_tail = vec![0i16; NPNO_OVERLAP_FRAMES * channels];
    let mut next_tail = vec![0i16; NPNO_OVERLAP_FRAMES * channels];
    let mut pcm_cursor = 0usize;

    for (rec_idx, rec) in records.iter().enumerate() {
        let frames_usize = rec.frame_count as usize;
        let rec_samples = frames_usize * channels;
        let rec_pcm_slice = &mut pcm[pcm_cursor..pcm_cursor + rec_samples];

        decode_npno_record(
            src,
            payload_base + rec.audio_offset as u64,
            rec,
            channels,
            stride,
            &mut blk_buf,
            &mut prev_tail,
            &mut next_tail,
            rec_pcm_slice,
        )
        .map_err(|e| format!("NPNO record {rec_idx}: {e}"))?;

        let flag_tag = match rec.flags {
            0 => "atk",
            1 => "ped",
            2 => "rel",
            other => {
                // Unknown flag variant still preserved safely
                if other > 2 { "aux" } else { "atk" }
            }
        };
        let loop_enabled = rec.loop_length > 0 && rec.flags != 2;
        let loop_start = if loop_enabled { rec.loop_start } else { 0 };
        let loop_end = if loop_enabled {
            rec.loop_start + rec.loop_length
        } else {
            rec.frame_count
        };

        samples.push(SampleMeta {
            name: format!(
                "{}_{}_f{:03}",
                midi_note_name(rec.midi_root),
                flag_tag,
                rec.floor
            ),
            sample_rate: NPNO_SAMPLE_RATE,
            bit_depth: 16,
            num_channels: channels,
            num_frames: rec.frame_count,
            root_key: rec.midi_root,
            fine_tune_cents: 0,
            sample_start: 0,
            sample_end: rec.frame_count,
            loop_enabled,
            loop_type: LoopType::Forward,
            loop_start,
            loop_end,
            xfade_length: 0,
            pcm_offset_samples: pcm_cursor,
            pcm_len_samples: rec_samples,
        });

        pcm_cursor += rec_samples;
    }

    deduplicate_sample_names(&mut samples);

    // Compute contiguous MIDI key ranges for each internal root key
    let key_ranges_by_root = compute_key_ranges_by_root(&key_root);

    let mut attack_layer = Layer::new("Attack", TriggerMode::Attack);
    let mut pedal_layer = Layer::new("Pedal", TriggerMode::Attack);
    let mut release_layer = Layer::new("Release", TriggerMode::Release);

    // Group records by (internal_root, flags)
    for internal_root in 0u8..128 {
        let ranges = &key_ranges_by_root[internal_root as usize];
        if ranges.is_empty() {
            continue;
        }

        for flag in [0u8, 1u8, 2u8] {
            let group_indices: Vec<usize> = records
                .iter()
                .enumerate()
                .filter(|(_, r)| r.internal_root == internal_root && r.flags == flag)
                .map(|(idx, _)| idx)
                .collect();

            if group_indices.is_empty() {
                continue;
            }

            let floors: Vec<u32> = group_indices.iter().map(|&idx| records[idx].floor).collect();
            let vel_ranges = npno_velocity_ranges(&floors);

            let target_layer = match flag {
                0 => &mut attack_layer,
                1 => &mut pedal_layer,
                _ => &mut release_layer,
            };

            for (&sample_idx, vel_opt) in group_indices.iter().zip(vel_ranges.iter()) {
                let Some((vel_low, vel_high)) = *vel_opt else {
                    continue;
                };
                let rec = &records[sample_idx];
                let articulation = compute_npno_zone_articulation(rec);

                for &(key_low, key_high) in ranges {
                    target_layer.zones.push(Zone {
                        key_low,
                        key_high,
                        vel_low,
                        vel_high,
                        root_key: Some(rec.midi_root),
                        fine_tune_cents: 0,
                        attenuation_db: 0.0,
                        pan: 0.0,
                        sample_id: sample_idx,
                        articulation,
                    });
                }
            }
        }
    }

    let mut inst = Instrument::new(0, inst_name.clone());
    if !attack_layer.zones.is_empty() {
        inst.layers.push(attack_layer);
    }
    if !pedal_layer.zones.is_empty() {
        inst.layers.push(pedal_layer);
    }
    if !release_layer.zones.is_empty() {
        inst.layers.push(release_layer);
    }

    let bank = BankOutput {
        name: inst_name,
        instruments: vec![inst],
        samples,
        pcm,
    };
    bank.validate()?;
    Ok(bank)
}

#[allow(clippy::too_many_arguments)]
fn decode_npno_record(
    src: &dyn ByteSource,
    audio_start: u64,
    rec: &NpnoRecord,
    channels: usize,
    stride: usize,
    blk_buf: &mut [u8],
    prev_tail: &mut [i16],
    next_tail: &mut [i16],
    out_planar: &mut [f32],
) -> Result<(), String> {
    let total_frames = rec.frame_count as usize;
    let mut hist = rec.seeds;
    let mut out_frame = 0usize;

    for b in 0..(rec.block_count as usize) {
        src.read_exact_at(audio_start + (b * stride) as u64, blk_buf)?;

        let header = blk_buf[1];
        let order = header >> 5;
        let bits = (header & 0x1F) as u32;
        if order > 4 || bits == 0 || bits > 16 {
            return Err(format!(
                "Unsupported NPNO sample payload (block {b}: order={order}, bits={bits})"
            ));
        }

        let frames = ((stride * 8 - 16) / (bits as usize)) / channels;
        if frames < NPNO_OVERLAP_FRAMES + 1 {
            return Err(format!(
                "Compressed block {b} has no playable frames ({frames})"
            ));
        }

        let emit_frames = frames - NPNO_OVERLAP_FRAMES;
        if out_frame + emit_frames > total_frames {
            return Err(format!(
                "Declared frame count does not match compressed blocks ({} > {total_frames})",
                out_frame + emit_frames
            ));
        }

        let mut acc: u64 = 0;
        let mut nbits: u32 = 0;
        let mut pos: usize = 2;
        let mask = (1u64 << bits) - 1;
        let sign_bit = 1u64 << (bits - 1);
        let mut hist_entering_tail = hist;

        for f in 0..frames {
            for c in 0..channels {
                while nbits < bits {
                    if pos + 1 >= stride {
                        return Err(format!("Compressed block {b} bitstream truncated"));
                    }
                    let word = ((blk_buf[pos] as u64) << 8) | (blk_buf[pos + 1] as u64);
                    pos += 2;
                    acc |= word << nbits;
                    nbits += 16;
                }
                let raw = acc & mask;
                acc >>= bits;
                nbits -= bits;

                let residual = if (raw & sign_bit) != 0 {
                    (raw | !mask) as i64 as i32
                } else {
                    raw as i32
                };

                let h = &mut hist[c];
                let pred = match order {
                    0 => 0,
                    1 => h[3],
                    2 => 2 * h[3] - h[2],
                    3 => 3 * h[3] - 3 * h[2] + h[1],
                    4 => 4 * h[3] - 6 * h[2] + 4 * h[1] - h[0],
                    _ => unreachable!(),
                };
                let val = residual + pred;
                if !(i16::MIN as i32..=i16::MAX as i32).contains(&val) {
                    return Err(format!(
                        "Decoded PCM sample out of int16 range ({val}) at block {b} frame {f} ch {c}"
                    ));
                }
                *h = [h[1], h[2], h[3], val];

                let sample_i16 = val as i16;
                if b > 0 && f < NPNO_OVERLAP_FRAMES && prev_tail[f * channels + c] != sample_i16 {
                    return Err(format!(
                        "64-frame overlap mismatch at block {b} frame {f} ch {c} (expected {}, got {sample_i16})",
                        prev_tail[f * channels + c]
                    ));
                }

                if f < emit_frames {
                    out_planar[c * total_frames + out_frame + f] = (sample_i16 as f32) / 32768.0;
                } else {
                    next_tail[(f - emit_frames) * channels + c] = sample_i16;
                }
            }

            if f + 1 == emit_frames {
                hist_entering_tail = hist;
            }
        }

        prev_tail.copy_from_slice(next_tail);
        hist = hist_entering_tail;
        out_frame += emit_frames;
    }

    if out_frame != total_frames {
        return Err(format!(
            "Decoder produced an unexpected frame count ({out_frame} != {total_frames})"
        ));
    }

    Ok(())
}

/// Computes velocity ranges `[vel_low, vel_high]` for a sorted list of attenuation `floor`s
/// within a single `(root_key, flags)` group, matching `nord::npnoVelocityRanges`.
pub fn npno_velocity_ranges(floors: &[u32]) -> Vec<Option<(u8, u8)>> {
    if floors.is_empty() {
        return Vec::new();
    }

    let mut thresholds = Vec::with_capacity(floors.len());
    thresholds.push(0u32);
    for i in 1..floors.len() {
        let a = floors[i - 1];
        let b = floors[i];
        let thresh = if b >= a {
            b - (b - a) / 2
        } else {
            b
        };
        thresholds.push(thresh);
    }

    let mut ranges: Vec<Option<(u8, u8)>> = vec![None; floors.len()];
    for v in 1u8..=127 {
        let target = (-200.0 * (v as f64 / 127.0).log10()).clamp(0.0, 200.0);
        let mut chosen = 0usize;
        for (i, &th) in thresholds.iter().enumerate() {
            if (th as f64) <= target {
                chosen = i;
            }
        }
        match &mut ranges[chosen] {
            Some((lo, hi)) => {
                if v < *lo {
                    *lo = v;
                }
                if v > *hi {
                    *hi = v;
                }
            }
            None => {
                ranges[chosen] = Some((v, v));
            }
        }
    }

    // Open-bottom convention: layer receiving v == 1 covers down to 0
    for (lo, _) in ranges.iter_mut().flatten() {
        if *lo == 1 {
            *lo = 0;
        }
    }

    ranges
}

/// Groups contiguous internal keys sharing the same internal root key and
/// converts them to standard MIDI key ranges (`internal + 4`, within `0..=127`).
fn compute_key_ranges_by_root(key_root: &[u8; 128]) -> Vec<Vec<(u8, u8)>> {
    let mut by_root: Vec<Vec<(u8, u8)>> = vec![Vec::new(); 128];
    let mut k = 0usize;
    while k < 124 {
        let root = key_root[k];
        if root == 0xFF {
            k += 1;
            continue;
        }
        let start = (k + 4) as u8;
        while k + 1 < 124 && key_root[k + 1] == root {
            k += 1;
        }
        let end = (k + 4) as u8;
        by_root[root as usize].push((start, end));
        k += 1;
    }
    by_root
}

/// Converts NPNO `loop_start` + Q1.23 `decay_coeff` (`+0x2E`) into a per-zone
/// `Articulation` with `hold_secs` and `decay_secs` (`RT60`).
fn compute_npno_zone_articulation(rec: &NpnoRecord) -> Option<Articulation> {
    if rec.flags == 2 || rec.loop_length == 0 {
        return None;
    }
    if rec.decay_coeff == 0 || rec.decay_coeff >= 0x0080_0000 {
        return None;
    }
    let c = (rec.decay_coeff as f64) / 8_388_608.0;
    let db_per_sec = -20.0 * c.log10() * (NPNO_SAMPLE_RATE as f64);
    if !db_per_sec.is_finite() || db_per_sec <= 0.0 {
        return None;
    }
    let rt60 = (60.0 / db_per_sec) as f32;
    let hold_secs = (rec.loop_start as f32) / (NPNO_SAMPLE_RATE as f32);
    if !rt60.is_finite() || !hold_secs.is_finite() {
        return None;
    }
    Some(Articulation {
        amp_envelope: AhdsrEnvelope {
            delay_secs: 0.0,
            attack_secs: 0.0,
            hold_secs,
            decay_secs: rt60,
            sustain_level: 0.0,
            release_secs: 0.25,
        },
    })
}
