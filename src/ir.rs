use std::fmt::Write as _;

/// Trigger mode matching `sb_core::TriggerMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerMode {
    Attack,
    Release,
}

impl TriggerMode {
    pub fn as_str(self) -> &'static str {
        match self {
            TriggerMode::Attack => "Attack",
            TriggerMode::Release => "Release",
        }
    }
}

/// Loop mode matching `sb_core::LoopType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopType {
    Forward,
}

impl LoopType {
    pub fn as_str(self) -> &'static str {
        match self {
            LoopType::Forward => "Forward",
        }
    }
}

/// DAHDSR envelope matching `sb_core::AhdsrEnvelope`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhdsrEnvelope {
    pub delay_secs: f32,
    pub attack_secs: f32,
    pub hold_secs: f32,
    pub decay_secs: f32,
    pub sustain_level: f32,
    pub release_secs: f32,
}

impl Default for AhdsrEnvelope {
    fn default() -> Self {
        Self {
            delay_secs: 0.0,
            attack_secs: 0.001,
            hold_secs: 0.0,
            decay_secs: 0.1,
            sustain_level: 1.0,
            release_secs: 0.05,
        }
    }
}

/// Articulation parameters matching `sb_core::Articulation`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Articulation {
    pub amp_envelope: AhdsrEnvelope,
}

/// Single key/velocity zone matching `sb_core::Zone`.
#[derive(Debug, Clone, PartialEq)]
pub struct Zone {
    pub key_low: u8,
    pub key_high: u8,
    pub vel_low: u8,
    pub vel_high: u8,
    pub root_key: Option<u8>,
    pub fine_tune_cents: i16,
    pub attenuation_db: f32,
    pub pan: f32,
    pub sample_id: usize,
    pub articulation: Option<Articulation>,
}

/// Instrument layer matching `sb_core::Layer`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub name: String,
    pub trigger: TriggerMode,
    pub key_low: u8,
    pub key_high: u8,
    pub vel_low: u8,
    pub vel_high: u8,
    pub zones: Vec<Zone>,
}

impl Layer {
    pub fn new(name: impl Into<String>, trigger: TriggerMode) -> Self {
        Self {
            name: name.into(),
            trigger,
            key_low: 0,
            key_high: 127,
            vel_low: 0,
            vel_high: 127,
            zones: Vec::new(),
        }
    }
}

/// Instrument matching `sb_core::Instrument`.
#[derive(Debug, Clone, PartialEq)]
pub struct Instrument {
    pub id: u32,
    pub name: String,
    pub midi_bank: u16,
    pub midi_program: u8,
    pub gain_db: f32,
    pub transpose_semitones: i8,
    pub fine_tune_cents: i16,
    pub layers: Vec<Layer>,
}

impl Instrument {
    pub fn new(id: u32, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            midi_bank: 0,
            midi_program: 0,
            gain_db: 0.0,
            transpose_semitones: 0,
            fine_tune_cents: 0,
            layers: Vec::new(),
        }
    }
}

/// Sample metadata matching `BankInterchange::samples` (`SampleMeta`).
#[derive(Debug, Clone, PartialEq)]
pub struct SampleMeta {
    pub name: String,
    pub sample_rate: u32,
    pub bit_depth: u16,
    pub num_channels: usize,
    pub num_frames: u32,
    pub root_key: u8,
    pub fine_tune_cents: i16,
    pub sample_start: u32,
    pub sample_end: u32,
    pub loop_enabled: bool,
    pub loop_type: LoopType,
    pub loop_start: u32,
    pub loop_end: u32,
    pub xfade_length: u32,
    pub pcm_offset_samples: usize,
    pub pcm_len_samples: usize,
}

/// Complete SampleBench interchange bank (JSON metadata + planar f32 PCM).
#[derive(Debug, Clone)]
pub struct BankOutput {
    pub name: String,
    pub instruments: Vec<Instrument>,
    pub samples: Vec<SampleMeta>,
    pub pcm: Vec<f32>,
}

impl BankOutput {
    /// Validates all `SampleBank::validate()` invariants before handing data to the host.
    pub fn validate(&self) -> Result<(), String> {
        let total_pcm = self.pcm.len();

        for (idx, s) in self.samples.iter().enumerate() {
            if s.num_channels == 0 || s.num_channels > 2 {
                return Err(format!("sample {idx}: invalid channel count {}", s.num_channels));
            }
            if s.sample_rate == 0 {
                return Err(format!("sample {idx}: zero sample rate"));
            }
            if s.root_key > 127 {
                return Err(format!("sample {idx}: root_key {} > 127", s.root_key));
            }
            if s.sample_start > s.sample_end || s.sample_end > s.num_frames {
                return Err(format!(
                    "sample {idx}: invalid sample bounds {}..{} (frames {})",
                    s.sample_start, s.sample_end, s.num_frames
                ));
            }
            if s.loop_start > s.loop_end || s.loop_end > s.num_frames {
                return Err(format!(
                    "sample {idx}: invalid loop bounds {}..{} (frames {})",
                    s.loop_start, s.loop_end, s.num_frames
                ));
            }
            let expected_len = s
                .num_channels
                .checked_mul(s.num_frames as usize)
                .ok_or_else(|| format!("sample {idx}: pcm_len overflow"))?;
            if s.pcm_len_samples != expected_len {
                return Err(format!(
                    "sample {idx}: pcm_len_samples {} != expected {expected_len}",
                    s.pcm_len_samples
                ));
            }
            let end = s
                .pcm_offset_samples
                .checked_add(s.pcm_len_samples)
                .ok_or_else(|| format!("sample {idx}: pcm_offset overflow"))?;
            if end > total_pcm {
                return Err(format!(
                    "sample {idx}: PCM slice {}..{} exceeds buffer {}",
                    s.pcm_offset_samples, end, total_pcm
                ));
            }
        }

        for (i_idx, inst) in self.instruments.iter().enumerate() {
            if inst.midi_program > 127 {
                return Err(format!("instrument {i_idx}: midi_program > 127"));
            }
            if inst.midi_bank > 16383 {
                return Err(format!("instrument {i_idx}: midi_bank > 16383"));
            }
            if !inst.gain_db.is_finite() {
                return Err(format!("instrument {i_idx}: non-finite gain_db"));
            }
            for (l_idx, layer) in inst.layers.iter().enumerate() {
                if layer.key_low > layer.key_high || layer.key_high > 127 {
                    return Err(format!(
                        "instrument {i_idx} layer {l_idx}: invalid key range {}..{}",
                        layer.key_low, layer.key_high
                    ));
                }
                if layer.vel_low > layer.vel_high || layer.vel_high > 127 {
                    return Err(format!(
                        "instrument {i_idx} layer {l_idx}: invalid vel range {}..{}",
                        layer.vel_low, layer.vel_high
                    ));
                }
                for (z_idx, z) in layer.zones.iter().enumerate() {
                    if z.sample_id >= self.samples.len() {
                        return Err(format!(
                            "instrument {i_idx} layer {l_idx} zone {z_idx}: sample_id {} out of range",
                            z.sample_id
                        ));
                    }
                    if z.key_low > z.key_high || z.key_high > 127 {
                        return Err(format!(
                            "instrument {i_idx} layer {l_idx} zone {z_idx}: invalid key range {}..{}",
                            z.key_low, z.key_high
                        ));
                    }
                    if z.vel_low > z.vel_high || z.vel_high > 127 {
                        return Err(format!(
                            "instrument {i_idx} layer {l_idx} zone {z_idx}: invalid vel range {}..{}",
                            z.vel_low, z.vel_high
                        ));
                    }
                    if let Some(rk) = z.root_key {
                        if rk > 127 {
                            return Err(format!(
                                "instrument {i_idx} layer {l_idx} zone {z_idx}: root_key {rk} > 127"
                            ));
                        }
                    }
                    if !z.attenuation_db.is_finite() || z.attenuation_db < 0.0 {
                        return Err(format!(
                            "instrument {i_idx} layer {l_idx} zone {z_idx}: invalid attenuation_db {}",
                            z.attenuation_db
                        ));
                    }
                    if !z.pan.is_finite() || !(-1.0..=1.0).contains(&z.pan) {
                        return Err(format!(
                            "instrument {i_idx} layer {l_idx} zone {z_idx}: invalid pan {}",
                            z.pan
                        ));
                    }
                    if let Some(art) = z.articulation {
                        validate_env(&art.amp_envelope)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Serializes metadata to `BankInterchange` JSON (`schema_version = 1`).
    pub fn to_interchange_json(&self) -> String {
        let mut out = String::with_capacity(1024 + self.samples.len() * 256);
        out.push_str("{\"schema_version\":1,\"name\":");
        push_json_str(&mut out, &self.name);

        out.push_str(",\"instruments\":[");
        for (i, inst) in self.instruments.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"id\":{},\"name\":", inst.id);
            push_json_str(&mut out, &inst.name);
            let _ = write!(
                out,
                ",\"midi_bank\":{},\"midi_program\":{},\"gain_db\":{},\"transpose_semitones\":{},\"fine_tune_cents\":{},\"layers\":[",
                inst.midi_bank,
                inst.midi_program,
                fmt_f32(inst.gain_db),
                inst.transpose_semitones,
                inst.fine_tune_cents
            );
            for (l_i, layer) in inst.layers.iter().enumerate() {
                if l_i > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":");
                push_json_str(&mut out, &layer.name);
                let _ = write!(
                    out,
                    ",\"trigger\":\"{}\",\"key_low\":{},\"key_high\":{},\"vel_low\":{},\"vel_high\":{},\"zones\":[",
                    layer.trigger.as_str(),
                    layer.key_low,
                    layer.key_high,
                    layer.vel_low,
                    layer.vel_high
                );
                for (z_i, z) in layer.zones.iter().enumerate() {
                    if z_i > 0 {
                        out.push(',');
                    }
                    let _ = write!(
                        out,
                        "{{\"key_low\":{},\"key_high\":{},\"vel_low\":{},\"vel_high\":{},\"root_key\":",
                        z.key_low, z.key_high, z.vel_low, z.vel_high
                    );
                    match z.root_key {
                        Some(rk) => {
                            let _ = write!(out, "{rk}");
                        }
                        None => out.push_str("null"),
                    }
                    let _ = write!(
                        out,
                        ",\"fine_tune_cents\":{},\"attenuation_db\":{},\"pan\":{},\"sample_id\":{}",
                        z.fine_tune_cents,
                        fmt_f32(z.attenuation_db),
                        fmt_f32(z.pan),
                        z.sample_id
                    );
                    if let Some(art) = z.articulation {
                        out.push_str(",\"articulation\":");
                        push_articulation_json(&mut out, &art);
                    }
                    out.push('}');
                }
                out.push_str("]}");
            }
            out.push_str("]}");
        }

        out.push_str("],\"samples\":[");
        for (i, s) in self.samples.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_str(&mut out, &s.name);
            let _ = write!(
                out,
                ",\"sample_rate\":{},\"bit_depth\":{},\"num_channels\":{},\"num_frames\":{},\"root_key\":{},\"fine_tune_cents\":{},\"sample_start\":{},\"sample_end\":{},\"loop_enabled\":{},\"loop_type\":\"{}\",\"loop_start\":{},\"loop_end\":{},\"xfade_length\":{},\"paired_stereo_index\":null,\"pcm_offset_samples\":{},\"pcm_len_samples\":{}}}",
                s.sample_rate,
                s.bit_depth,
                s.num_channels,
                s.num_frames,
                s.root_key,
                s.fine_tune_cents,
                s.sample_start,
                s.sample_end,
                s.loop_enabled,
                s.loop_type.as_str(),
                s.loop_start,
                s.loop_end,
                s.xfade_length,
                s.pcm_offset_samples,
                s.pcm_len_samples
            );
        }
        out.push_str("]}");
        out
    }

    /// Returns a zero-copy little-endian byte view of the planar `f32` PCM buffer.
    #[cfg(target_endian = "little")]
    pub fn pcm_le_bytes(&self) -> &[u8] {
        let ptr = self.pcm.as_ptr() as *const u8;
        let len = self.pcm.len() * std::mem::size_of::<f32>();
        // SAFETY: `f32` has no padding bytes, target is little-endian, and `self.pcm`
        // remains borrowed immutably for the lifetime of the returned slice.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn validate_env(env: &AhdsrEnvelope) -> Result<(), String> {
    let vals = [
        env.delay_secs,
        env.attack_secs,
        env.hold_secs,
        env.decay_secs,
        env.release_secs,
    ];
    for v in vals {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("invalid envelope time {v}"));
        }
    }
    if !env.sustain_level.is_finite() || !(0.0..=1.0).contains(&env.sustain_level) {
        return Err(format!("invalid envelope sustain_level {}", env.sustain_level));
    }
    Ok(())
}

fn push_env_json(out: &mut String, env: &AhdsrEnvelope) {
    let _ = write!(
        out,
        "{{\"delay_secs\":{},\"attack_secs\":{},\"hold_secs\":{},\"decay_secs\":{},\"sustain_level\":{},\"release_secs\":{}}}",
        fmt_f32(env.delay_secs),
        fmt_f32(env.attack_secs),
        fmt_f32(env.hold_secs),
        fmt_f32(env.decay_secs),
        fmt_f32(env.sustain_level),
        fmt_f32(env.release_secs)
    );
}

fn push_articulation_json(out: &mut String, art: &Articulation) {
    let def_env = AhdsrEnvelope::default();
    out.push_str("{\"amp_envelope\":");
    push_env_json(out, &art.amp_envelope);
    out.push_str(",\"filter_envelope\":");
    push_env_json(out, &def_env);
    out.push_str(",\"filter_env_depth_cents\":0.0,\"pitch_envelope\":");
    push_env_json(out, &def_env);
    out.push_str(",\"pitch_env_depth_cents\":0.0,\"filter\":{\"filter_type\":\"None\",\"cutoff_hz\":20000.0,\"resonance_q\":1.0,\"vel_to_cutoff_cents\":0.0,\"key_to_cutoff_cents\":0.0},\"mod_lfo\":{\"frequency_hz\":5.0,\"delay_secs\":0.0,\"pitch_depth_cents\":0.0,\"filter_depth_cents\":0.0,\"amp_depth_db\":0.0},\"vibrato_lfo\":{\"frequency_hz\":5.0,\"delay_secs\":0.0,\"depth\":0.0}}");
}

fn fmt_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Ensures sample names are unique within a bank by appending `_2`, `_3`, etc. if needed.
pub fn deduplicate_sample_names(samples: &mut [SampleMeta]) {
    let mut counts = std::collections::HashMap::<String, usize>::new();
    for s in samples.iter_mut() {
        let key = s.name.to_ascii_lowercase();
        let entry = counts.entry(key).or_insert(0);
        *entry += 1;
        if *entry > 1 {
            s.name = format!("{}_{}", s.name, *entry);
        }
    }
}
