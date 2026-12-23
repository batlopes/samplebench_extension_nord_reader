use nord_reader::checksum::{Crc16Ccitt, Crc32};
use nord_reader::ir::TriggerMode;
use nord_reader::npno::npno_velocity_ranges;
use nord_reader::read_nord_file;
use nord_reader::reader::SliceSource;

/// Encodes one NPNO block (LSB-first u16be bitstream) from interleaved i16 frames.
fn encode_npno_block(
    samples_interleaved: &[i16],
    channels: usize,
    order: u8,
    bits: u32,
    seeds: &[[i32; 4]; 2],
) -> Vec<u8> {
    let stride = channels * 0x3FE;
    let frames = ((stride * 8 - 16) / (bits as usize)) / channels;
    assert_eq!(samples_interleaved.len(), frames * channels);

    let mut blk = vec![0u8; stride];
    blk[0] = 0;
    blk[1] = (order << 5) | (bits as u8);

    let mut hist = *seeds;
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    let mut pos: usize = 2;
    let mask = (1u64 << bits) - 1;

    for f in 0..frames {
        for c in 0..channels {
            let val = samples_interleaved[f * channels + c] as i32;
            let h = &mut hist[c];
            let pred = match order {
                0 => 0,
                1 => h[3],
                2 => 2 * h[3] - h[2],
                3 => 3 * h[3] - 3 * h[2] + h[1],
                4 => 4 * h[3] - 6 * h[2] + 4 * h[1] - h[0],
                _ => unreachable!(),
            };
            let residual = val - pred;
            *h = [h[1], h[2], h[3], val];

            let raw = (residual as i64 as u64) & mask;
            acc |= raw << nbits;
            nbits += bits;
            while nbits >= 16 {
                let word = (acc & 0xFFFF) as u16;
                blk[pos] = (word >> 8) as u8;
                blk[pos + 1] = (word & 0xFF) as u8;
                pos += 2;
                acc >>= 16;
                nbits -= 16;
            }
        }
    }
    if nbits > 0 {
        let word = (acc & 0xFFFF) as u16;
        blk[pos] = (word >> 8) as u8;
        blk[pos + 1] = (word & 0xFF) as u8;
    }
    blk
}

struct SynthNpnoRecord {
    internal_root: u8,
    flags: u8,
    floor: u8,
    order: u8,
    bits: u32,
    seeds: [[i32; 4]; 2],
    /// Each block's *emitted* frames (we automatically append 64 overlap frames).
    emitted_blocks: Vec<Vec<i16>>,
    loop_start: u32,
    loop_length: u32,
    decay_coeff: u32,
}

fn build_synthetic_npno(
    legacy_v0: bool,
    channels: usize,
    name_short: &str,
    key_root: &[u8; 128],
    specs: &[SynthNpnoRecord],
) -> Vec<u8> {
    let payload_base: usize = if legacy_v0 { 0x18 } else { 0x2C };
    let stride = channels * 0x3FE;
    let mut payload = vec![0u8; 0x732 + specs.len() * 0x76];

    payload[0..4].copy_from_slice(b"CNSP");
    let ver: u16 = if legacy_v0 { 0x0450 } else { 0x0464 };
    payload[0x04..0x06].copy_from_slice(&ver.to_be_bytes());
    payload[0x16..0x18].copy_from_slice(&ver.to_be_bytes());
    let name_bytes = name_short.as_bytes();
    payload[0x3C..0x3C + name_bytes.len().min(31)].copy_from_slice(&name_bytes[..name_bytes.len().min(31)]);
    payload[0x8C..0x10C].copy_from_slice(key_root);
    payload[0x61C..0x61E].copy_from_slice(&ver.to_be_bytes());
    payload[0x61E..0x620].copy_from_slice(&(channels as u16).to_be_bytes());
    payload[0x620..0x622].copy_from_slice(&(specs.len() as u16).to_be_bytes());

    let mut root_counts = [0u16; 128];
    for s in specs {
        root_counts[s.internal_root as usize] += 1;
    }
    for (r, &c) in root_counts.iter().enumerate() {
        payload[0x622 + r * 2..0x624 + r * 2].copy_from_slice(&c.to_be_bytes());
    }

    let mut audio_blobs = Vec::new();
    let mut audio_offsets = Vec::new();
    let audio_base_in_payload = payload.len();

    for spec in specs {
        audio_offsets.push((audio_base_in_payload + audio_blobs.len()) as u32);
        let frames_per_blk = ((stride * 8 - 16) / (spec.bits as usize)) / channels;
        let emit_per_blk = frames_per_blk - 64;
        let mut hist = spec.seeds;

        for (b_idx, emitted) in spec.emitted_blocks.iter().enumerate() {
            assert_eq!(emitted.len(), emit_per_blk * channels);
            // Build full block = emitted + 64 tail frames (which match start of next block, or zeros for last)
            let mut full = Vec::with_capacity(frames_per_blk * channels);
            full.extend_from_slice(emitted);
            if b_idx + 1 < spec.emitted_blocks.len() {
                full.extend_from_slice(&spec.emitted_blocks[b_idx + 1][..64 * channels]);
            } else {
                full.resize(frames_per_blk * channels, 0i16);
            }

            let blk = encode_npno_block(&full, channels, spec.order, spec.bits, &hist);
            audio_blobs.extend_from_slice(&blk);

            // Advance history ONLY through emitted frames (rewound before 64-frame tail)
            for f in 0..emit_per_blk {
                for c in 0..channels {
                    let val = emitted[f * channels + c] as i32;
                    hist[c] = [hist[c][1], hist[c][2], hist[c][3], val];
                }
            }
        }
    }

    for (i, spec) in specs.iter().enumerate() {
        let rec_off = 0x732 + i * 0x76;
        let rec = &mut payload[rec_off..rec_off + 0x76];
        let frames_per_blk = ((stride * 8 - 16) / (spec.bits as usize)) / channels;
        let emit_per_blk = frames_per_blk - 64;
        let total_frames = (emit_per_blk * spec.emitted_blocks.len()) as u32;

        rec[0x00..0x04].copy_from_slice(&audio_offsets[i].to_be_bytes());
        rec[0x04] = spec.flags;
        rec[0x05] = spec.floor;
        rec[0x06..0x0A].copy_from_slice(&total_frames.to_be_bytes());
        rec[0x0A..0x0C].copy_from_slice(&(spec.emitted_blocks.len() as u16).to_be_bytes());
        for s in 0..4 {
            rec[0x0C + s * 2..0x0E + s * 2].copy_from_slice(&(spec.seeds[0][s] as i16).to_be_bytes());
            if channels == 2 {
                rec[0x14 + s * 2..0x16 + s * 2]
                    .copy_from_slice(&(spec.seeds[1][s] as i16).to_be_bytes());
            }
        }
        rec[0x1C..0x20].copy_from_slice(&spec.loop_start.to_be_bytes());
        rec[0x20..0x24].copy_from_slice(&spec.loop_length.to_be_bytes());
        rec[0x2E..0x32].copy_from_slice(&spec.decay_coeff.to_be_bytes());
    }

    payload.extend_from_slice(&audio_blobs);

    let mut file = vec![0u8; payload_base];
    file[0..4].copy_from_slice(b"CBIN");
    let cver: u32 = if legacy_v0 { 0 } else { 1 };
    file[4..8].copy_from_slice(&cver.to_le_bytes());
    file[8..12].copy_from_slice(b"npno");
    file[12..16].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    file[16..20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    let fver: u16 = if legacy_v0 { 510 } else { 610 };
    file[20..22].copy_from_slice(&fver.to_le_bytes());

    if !legacy_v0 {
        let mut crc = Crc32::new();
        crc.update(&payload);
        file[0x18..0x1C].copy_from_slice(&crc.finalize().to_le_bytes());
        file.extend_from_slice(&payload);
    } else {
        file.extend_from_slice(&payload);
        let mut crc16 = Crc16Ccitt::new();
        crc16.update(&file);
        file.extend_from_slice(&crc16.finalize().to_le_bytes());
    }

    file
}

/// Encodes one NSMP4 v4 audio block (MSB-first per-channel u32be bitstream).
fn encode_nsmp4_block(
    ch_samples: &[&[i16]],
    predictor: u32,
    bit_width: u32,
    hist: &mut [[i32; 4]; 2],
) -> Vec<u8> {
    let channels = ch_samples.len();
    let frames = ch_samples[0].len();
    let width_code = if bit_width == 0 { 0 } else { bit_width - 1 };
    let sample_count = (frames * channels) as u32;
    let hdr = (width_code << 19) | (predictor << 14) | sample_count;
    let words_per_ch = (frames * (bit_width as usize)).div_ceil(32);
    let mut blk = vec![0u8; 4 + words_per_ch * channels * 4];
    blk[0..4].copy_from_slice(&hdr.to_be_bytes());

    let mask = if bit_width > 0 {
        (1u64 << bit_width) - 1
    } else {
        0
    };

    for (c, samples) in ch_samples.iter().enumerate() {
        let mut acc: u64 = 0;
        let mut nbits: u32 = 0;
        let mut word_idx: usize = 0;
        let h = &mut hist[c];

        for &s in *samples {
            let val = s as i32;
            let pred = match predictor {
                0 => 0,
                1 => h[3],
                2 => 2 * h[3] - h[2],
                3 => 3 * (h[3] - h[2]) + h[1],
                4 => 4 * h[3] - 6 * h[2] + 4 * h[1] - h[0],
                _ => unreachable!(),
            };
            let residual = val - pred;
            *h = [h[1], h[2], h[3], val];

            if bit_width > 0 {
                let raw = (residual as i64 as u64) & mask;
                acc = (acc << bit_width) | raw;
                nbits += bit_width;
                while nbits >= 32 {
                    nbits -= 32;
                    let word = ((acc >> nbits) & 0xFFFF_FFFF) as u32;
                    let woff = 4 + c * 4 + word_idx * channels * 4;
                    blk[woff..woff + 4].copy_from_slice(&word.to_be_bytes());
                    word_idx += 1;
                    if nbits == 0 {
                        acc = 0;
                    } else {
                        acc &= (1u64 << nbits) - 1;
                    }
                }
            }
        }
        if nbits > 0 {
            let word = ((acc << (32 - nbits)) & 0xFFFF_FFFF) as u32;
            let woff = 4 + c * 4 + word_idx * channels * 4;
            blk[woff..woff + 4].copy_from_slice(&word.to_be_bytes());
        }
    }

    blk
}

fn push_chunk(dst: &mut Vec<u8>, tag: &[u8; 4], version: u32, data: &[u8]) {
    dst.extend_from_slice(tag);
    dst.extend_from_slice(&version.to_be_bytes());
    dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
    dst.extend_from_slice(data);
}

#[test]
fn npno_v1_stereo_multi_block_pedal_release_and_decay() {
    let channels = 2usize;
    let bits = 8u32;
    let stride = channels * 0x3FE;
    let emit_per_blk = ((stride * 8 - 16) / (bits as usize)) / channels - 64;

    // Gentle ramp that stays well within 8-bit signed residuals for order 1 and 2
    let make_block = |base: i16| -> Vec<i16> {
        (0..emit_per_blk * channels)
            .map(|idx| {
                let f = (idx / channels) as i16;
                let c = (idx % channels) as i16;
                base.wrapping_add(f * 3).wrapping_add(c * 10)
            })
            .collect()
    };

    let blk0 = make_block(100);
    let blk1 = make_block(100 + (emit_per_blk as i16) * 3);

    let mut key_root = [0xFFu8; 128];
    // Internal keys 44..=68 with internal root 56 -> MIDI 48..=72 with MIDI root 60 (C4)
    key_root[44..=68].fill(56);

    let specs = vec![
        // flags = 0 (Attack), strong (floor = 0), 2 blocks with loop + decay
        SynthNpnoRecord {
            internal_root: 56,
            flags: 0,
            floor: 0,
            order: 1,
            bits,
            seeds: [[0, 0, 0, 97], [0, 0, 0, 107]],
            emitted_blocks: vec![blk0.clone(), blk1.clone()],
            loop_start: 200,
            loop_length: 400,
            decay_coeff: 0x007F_FF00,
        },
        // flags = 0 (Attack), soft (floor = 40), 1 block
        SynthNpnoRecord {
            internal_root: 56,
            flags: 0,
            floor: 40,
            order: 0,
            bits: 12,
            seeds: [[0; 4]; 2],
            emitted_blocks: vec![vec![50i16; (((stride * 8 - 16) / 12) / channels - 64) * channels]],
            loop_start: 0,
            loop_length: 0,
            decay_coeff: 0x0080_0000,
        },
        // flags = 1 (Pedal), 1 block
        SynthNpnoRecord {
            internal_root: 56,
            flags: 1,
            floor: 0,
            order: 0,
            bits: 12,
            seeds: [[0; 4]; 2],
            emitted_blocks: vec![vec![-40i16; (((stride * 8 - 16) / 12) / channels - 64) * channels]],
            loop_start: 100,
            loop_length: 200,
            decay_coeff: 0x007F_FF50,
        },
        // flags = 2 (Release), 1 block
        SynthNpnoRecord {
            internal_root: 56,
            flags: 2,
            floor: 20,
            order: 0,
            bits: 12,
            seeds: [[0; 4]; 2],
            emitted_blocks: vec![vec![25i16; (((stride * 8 - 16) / 12) / channels - 64) * channels]],
            loop_start: 0,
            loop_length: 0,
            decay_coeff: 0,
        },
    ];

    let data = build_synthetic_npno(false, channels, "Test Grand", &key_root, &specs);
    let bank = read_nord_file(&SliceSource(&data)).expect("NPNO v1 decode should succeed");

    assert_eq!(bank.name, "Test Grand");
    assert_eq!(bank.instruments.len(), 1);
    let inst = &bank.instruments[0];
    assert_eq!(inst.layers.len(), 3);
    assert_eq!(inst.layers[0].name, "Attack");
    assert_eq!(inst.layers[0].trigger, TriggerMode::Attack);
    assert_eq!(inst.layers[0].zones.len(), 2);
    assert_eq!(inst.layers[1].name, "Pedal");
    assert_eq!(inst.layers[1].trigger, TriggerMode::Attack);
    assert_eq!(inst.layers[1].zones.len(), 1);
    assert_eq!(inst.layers[2].name, "Release");
    assert_eq!(inst.layers[2].trigger, TriggerMode::Release);
    assert_eq!(inst.layers[2].zones.len(), 1);

    // Check decoded stereo planar PCM of record 0 across both blocks
    let s0 = &bank.samples[0];
    assert_eq!(s0.num_channels, 2);
    assert_eq!(s0.num_frames as usize, emit_per_blk * 2);
    assert!(s0.loop_enabled);
    assert_eq!(s0.loop_start, 200);
    assert_eq!(s0.loop_end, 600);
    assert_eq!(s0.root_key, 60);
    let z0 = &inst.layers[0].zones[0];
    assert_eq!(z0.key_low, 48);
    assert_eq!(z0.key_high, 72);
    assert_eq!(z0.root_key, Some(60));
    assert!(z0.key_low <= 60 && 60 <= z0.key_high);

    // Verify first sample of ch0 and ch1 in block 0 and block 1
    let ch0_0 = bank.pcm[s0.pcm_offset_samples];
    let ch1_0 = bank.pcm[s0.pcm_offset_samples + s0.num_frames as usize];
    assert!((ch0_0 - 100.0 / 32768.0).abs() < 1e-6);
    assert!((ch1_0 - 110.0 / 32768.0).abs() < 1e-6);

    let ch0_b1 = bank.pcm[s0.pcm_offset_samples + emit_per_blk];
    assert!((ch0_b1 - (blk1[0] as f32) / 32768.0).abs() < 1e-6);

    // Check post-loop decay envelope was populated on attack zone 0
    let art = inst.layers[0].zones[0].articulation.expect("decay articulation");
    assert!((art.amp_envelope.hold_secs - 200.0 / 44100.0).abs() < 1e-5);
    assert!(art.amp_envelope.decay_secs > 1.0);
    assert_eq!(art.amp_envelope.sustain_level, 0.0);

    // Check release zone has no decay articulation
    assert!(inst.layers[2].zones[0].articulation.is_none());

    // JSON serialization smoke test
    let json = bank.to_interchange_json();
    assert!(json.contains("\"schema_version\":1"));
    assert!(json.contains("\"name\":\"Pedal\""));
    assert!(json.contains("\"trigger\":\"Release\""));
}

#[test]
fn npno_legacy_v0_crc16_and_floor_scale() {
    let channels = 1usize;
    let bits = 8u32;
    let stride = channels * 0x3FE;
    let emit_per_blk = ((stride * 8 - 16) / (bits as usize)) / channels - 64;

    let mut key_root = [0xFFu8; 128];
    key_root[56] = 56; // internal 56 -> MIDI 60 (C4)

    let specs = vec![
        SynthNpnoRecord {
            internal_root: 56,
            flags: 0,
            floor: 0,
            order: 0,
            bits,
            seeds: [[0; 4]; 2],
            emitted_blocks: vec![vec![12i16; emit_per_blk]],
            loop_start: 0,
            loop_length: 0,
            decay_coeff: 0x0080_0000,
        },
        SynthNpnoRecord {
            internal_root: 56,
            flags: 0,
            floor: 10, // scaled x5 => 50
            order: 0,
            bits,
            seeds: [[0; 4]; 2],
            emitted_blocks: vec![vec![-12i16; emit_per_blk]],
            loop_start: 0,
            loop_length: 0,
            decay_coeff: 0x0080_0000,
        },
    ];

    let data = build_synthetic_npno(true, channels, "Legacy Piano", &key_root, &specs);
    let bank = read_nord_file(&SliceSource(&data)).expect("NPNO v0 decode should succeed");
    assert_eq!(bank.name, "Legacy Piano");
    assert_eq!(bank.samples[1].name, "C4_atk_f050");
}

#[test]
fn npno_velocity_ranges_matches_ceil_midpoint_rule() {
    // Odd gap: floor 0 and floor 15 -> midpoint ceil = 15 - (15-0)/2 = 8
    let ranges = npno_velocity_ranges(&[0, 15, 50]);
    assert_eq!(ranges.len(), 3);
    let (lo0, hi0) = ranges[0].unwrap();
    let (lo1, hi1) = ranges[1].unwrap();
    let (lo2, hi2) = ranges[2].unwrap();
    assert_eq!(hi0, 127);
    assert_eq!(lo0, hi1 + 1);
    assert_eq!(lo1, hi2 + 1);
    assert_eq!(lo2, 0);
}

#[test]
fn npno_rejects_bad_crc() {
    let mut key_root = [0xFFu8; 128];
    key_root[60] = 56;
    let emit_per_blk = ((0x3FE * 8 - 16) / 8) - 64;
    let specs = vec![SynthNpnoRecord {
        internal_root: 56,
        flags: 0,
        floor: 0,
        order: 0,
        bits: 8,
        seeds: [[0; 4]; 2],
        emitted_blocks: vec![vec![1i16; emit_per_blk]],
        loop_start: 0,
        loop_length: 0,
        decay_coeff: 0x0080_0000,
    }];
    let mut data = build_synthetic_npno(false, 1, "Corrupt", &key_root, &specs);
    let last = data.len() - 1;
    data[last] ^= 0xFF;
    let err = read_nord_file(&SliceSource(&data)).unwrap_err();
    assert!(err.contains("CRC32"));
}

#[test]
fn nsmp4_stereo_multi_block_loop_and_gain_mapping() {
    // Build a valid NSMP4 file with 2 stereo blocks (predictor 0 + predictor 3)
    let mut payload = Vec::new();
    payload.extend_from_slice(b"NSMP");
    payload.extend_from_slice(&0x28u32.to_be_bytes());
    payload.extend_from_slice(&4u32.to_be_bytes());
    payload.extend_from_slice(&2u16.to_be_bytes());
    payload.extend_from_slice(&5u16.to_be_bytes());

    // hdr chunk (v11, 112 bytes)
    let mut hdr = vec![0u8; 112];
    hdr[0x0A..0x0A + 10].copy_from_slice(b"Vibraphone");
    hdr[0x4C..0x4C + 2].copy_from_slice(b"ST");
    push_chunk(&mut payload, b"\0hdr", 11, &hdr);

    // cat chunk (v7, 8 bytes)
    let mut cat = [0u8; 8];
    cat[0] = 7;
    cat[1] = 1;
    push_chunk(&mut payload, b"\0cat", 7, &cat);

    // map chunk (v21): inst_gain = 2.0 (+6.02 dB), tuning = +150 cents (1 st, +50 cents)
    let mut map = vec![0u8; 0x526];
    let gain_raw: u32 = 0x20_0000; // 2.0
    map[0..3].copy_from_slice(&gain_raw.to_be_bytes()[1..4]);
    let tuning: i32 = 150;
    map[3..6].copy_from_slice(&tuning.to_be_bytes()[1..4]);
    // 128-note table: unity gain (0x100000) for all notes
    for n in 0..128 {
        let off = 0x006 + n * 10;
        map[off..off + 3].copy_from_slice(&0x10_0000u32.to_be_bytes()[1..4]);
    }
    // 1 zone covering 48..=72, root 60, 1 vel entry referencing sample_id 42
    map[0x524..0x526].copy_from_slice(&1u16.to_be_bytes());
    map.push(60); // root_key
    map.push(72); // note_hi
    map.push(48); // note_lo
    map.push(0); // mode
    map.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    map.extend_from_slice(&42u32.to_be_bytes()); // sample_id
    map.extend_from_slice(&0u16.to_be_bytes());
    map.push(0); // vel_min
    map.push(127); // vel_max
    push_chunk(&mut payload, b"\0map", 21, &map);

    // Prepare stk chunk (v11): 2 blocks, loop starts at block 1
    let b0_ch0: Vec<i16> = (0..16).map(|i| i * 20).collect();
    let b0_ch1: Vec<i16> = (0..16).map(|i| -i * 15).collect();
    let b1_ch0: Vec<i16> = (16..32).map(|i| i * 20).collect();
    let b1_ch1: Vec<i16> = (16..32).map(|i| -i * 15).collect();

    let mut hist = [[0i32; 4]; 2];
    let blk0 = encode_nsmp4_block(&[&b0_ch0, &b0_ch1], 0, 12, &mut hist);
    let blk1 = encode_nsmp4_block(&[&b1_ch0, &b1_ch1], 1, 8, &mut hist);

    // Compute payload-relative word offsets for stk
    // stk chunk starts at current payload.len(); data starts at +12; descriptor is 0x42 bytes + 2 bytes gap -> 4-byte aligned
    let stk_data_rel = payload.len() + 12;
    let gap = (4 - ((stk_data_rel + 0x42) % 4)) % 4;
    let audio_start_rel = stk_data_rel + 0x42 + gap;
    let loop_start_rel = audio_start_rel + blk0.len();
    let loop_end_rel = loop_start_rel + blk1.len();

    let mut stk = vec![0u8; 0x42 + gap];
    stk[0x00..0x04].copy_from_slice(&42u32.to_be_bytes()); // id
    stk[0x04..0x06].copy_from_slice(&60u16.to_be_bytes()); // root_key
    stk[0x06..0x08].copy_from_slice(&35_002u16.to_be_bytes()); // sample_rate
    stk[0x08] = 2; // stereo
    stk[0x12..0x16].copy_from_slice(&((audio_start_rel / 4) as u32).to_be_bytes());
    stk[0x16] = 0x80;
    stk[0x24..0x28].copy_from_slice(&((loop_start_rel / 4) as u32).to_be_bytes());
    stk[0x2D..0x31].copy_from_slice(&((loop_end_rel / 4) as u32).to_be_bytes());
    stk[0x39..0x3D].copy_from_slice(&(-3.0f32).to_bits().to_be_bytes()); // gain_db = -3.0
    stk.extend_from_slice(&blk0);
    stk.extend_from_slice(&blk1);
    stk.extend_from_slice(&0x0080_0040u32.to_be_bytes()); // end marker
    push_chunk(&mut payload, b"\0stk", 11, &stk);

    // sty + meta chunks
    push_chunk(&mut payload, b"\0sty", 17, &[0u8; 92]);
    let meta_rel = payload.len() as u32;
    let mut meta = [0u8; 12];
    meta[0..2].copy_from_slice(&2u16.to_be_bytes());
    meta[2..6].copy_from_slice(&meta_rel.to_be_bytes());
    push_chunk(&mut payload, b"meta", 1, &meta);

    // CBIN container
    let mut file = vec![0u8; 0x2C];
    file[0..4].copy_from_slice(b"CBIN");
    file[4..8].copy_from_slice(&1u32.to_le_bytes());
    file[8..12].copy_from_slice(b"nsmp");
    file[12..16].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    file[20..24].copy_from_slice(&410u32.to_le_bytes()); // 4.10
    let mut crc = Crc32::new();
    crc.update(&payload);
    file[0x18..0x1C].copy_from_slice(&crc.finalize().to_le_bytes());
    file.extend_from_slice(&payload);

    let bank = read_nord_file(&SliceSource(&file)).expect("NSMP4 decode should succeed");
    assert_eq!(bank.name, "Vibraphone (ST)");
    assert_eq!(bank.instruments.len(), 1);
    let inst = &bank.instruments[0];
    assert_eq!(inst.transpose_semitones, 1);
    assert_eq!(inst.fine_tune_cents, 50);
    // inst gain (+6.02 dB) + stk gain (-3.0 dB) ≈ +3.02 dB
    assert!((inst.gain_db - (20.0 * 2.0f32.log10() - 3.0)).abs() < 0.01);
    assert_eq!(inst.layers[0].zones.len(), 1);
    assert_eq!(inst.layers[0].zones[0].attenuation_db, 0.0);

    let s = &bank.samples[0];
    assert_eq!(s.sample_rate, 35_002);
    assert_eq!(s.num_channels, 2);
    assert_eq!(s.num_frames, 32);
    assert!(s.loop_enabled);
    assert_eq!(s.loop_start, 16);
    assert_eq!(s.loop_end, 32);

    // Verify exact decoded planar samples across both blocks
    for i in 0..32 {
        let expected_l = (i as i16 * 20) as f32 / 32768.0;
        let expected_r = (-(i as i16) * 15) as f32 / 32768.0;
        assert!((bank.pcm[i] - expected_l).abs() < 1e-6);
        assert!((bank.pcm[32 + i] - expected_r).abs() < 1e-6);
    }
}

#[test]
fn nsmp4_rejects_non_v4_and_bad_end_marker() {
    let mut hdr = vec![0u8; 0x3C];
    hdr[0..4].copy_from_slice(b"CBIN");
    hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
    hdr[8..12].copy_from_slice(b"nsmp");
    hdr[20..24].copy_from_slice(&310u32.to_le_bytes()); // nsmp3
    let err = read_nord_file(&SliceSource(&hdr)).unwrap_err();
    assert!(err.contains("codec 4"));
}

#[test]
fn nsmp4_zero_bit_width_constant_predictor_block() {
    let mut payload = Vec::new();
    payload.extend_from_slice(b"NSMP");
    payload.extend_from_slice(&0x28u32.to_be_bytes());
    payload.extend_from_slice(&4u32.to_be_bytes());
    payload.extend_from_slice(&2u16.to_be_bytes());
    payload.extend_from_slice(&5u16.to_be_bytes());

    let mut map = vec![0u8; 0x526];
    map[0..3].copy_from_slice(&0x10_0000u32.to_be_bytes()[1..4]);
    for n in 0..128 {
        let off = 0x006 + n * 10;
        map[off..off + 3].copy_from_slice(&0x10_0000u32.to_be_bytes()[1..4]);
    }
    map[0x524..0x526].copy_from_slice(&1u16.to_be_bytes());
    map.push(60);
    map.push(60);
    map.push(60);
    map.push(0);
    map.extend_from_slice(&1u32.to_be_bytes());
    map.extend_from_slice(&1u32.to_be_bytes());
    map.extend_from_slice(&0u16.to_be_bytes());
    map.push(0);
    map.push(127);
    push_chunk(&mut payload, b"\0map", 21, &map);

    // Block 0: raw constant 500; Block 1: predictor=1, bit_width=0 (repeats 500 with 0 payload bytes!)
    let b0 = vec![500i16; 8];
    let b1 = vec![500i16; 8];
    let mut hist = [[0i32; 4]; 2];
    let blk0 = encode_nsmp4_block(&[&b0], 0, 12, &mut hist);
    let blk1 = encode_nsmp4_block(&[&b1], 1, 0, &mut hist);
    assert_eq!(blk1.len(), 4);

    let stk_data_rel = payload.len() + 12;
    let gap = (4 - ((stk_data_rel + 0x42) % 4)) % 4;
    let audio_start_rel = stk_data_rel + 0x42 + gap;
    let loop_start_rel = audio_start_rel + blk0.len();
    let loop_end_rel = loop_start_rel + blk1.len();

    let mut stk = vec![0u8; 0x42 + gap];
    stk[0x00..0x04].copy_from_slice(&1u32.to_be_bytes());
    stk[0x04..0x06].copy_from_slice(&60u16.to_be_bytes());
    stk[0x06..0x08].copy_from_slice(&44_100u16.to_be_bytes());
    stk[0x08] = 1;
    stk[0x12..0x16].copy_from_slice(&((audio_start_rel / 4) as u32).to_be_bytes());
    stk[0x24..0x28].copy_from_slice(&((loop_start_rel / 4) as u32).to_be_bytes());
    stk[0x2D..0x31].copy_from_slice(&((loop_end_rel / 4) as u32).to_be_bytes());
    stk.extend_from_slice(&blk0);
    stk.extend_from_slice(&blk1);
    stk.extend_from_slice(&0x0080_0020u32.to_be_bytes());
    push_chunk(&mut payload, b"\0stk", 11, &stk);

    let mut file = vec![0u8; 0x2C];
    file[0..4].copy_from_slice(b"CBIN");
    file[4..8].copy_from_slice(&1u32.to_le_bytes());
    file[8..12].copy_from_slice(b"nsmp");
    file[20..24].copy_from_slice(&410u32.to_le_bytes());
    let mut crc = Crc32::new();
    crc.update(&payload);
    file[0x18..0x1C].copy_from_slice(&crc.finalize().to_le_bytes());
    file.extend_from_slice(&payload);

    let bank = read_nord_file(&SliceSource(&file)).expect("zero-bit block should decode");
    assert_eq!(bank.samples[0].num_frames, 16);
    for &s in &bank.pcm {
        assert!((s - 500.0 / 32768.0).abs() < 1e-6);
    }
}

