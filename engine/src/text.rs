use base64::Engine;
use rand::Rng;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

// =====================================================================
// BPE Tokenizer (tiktoken-compatible)
// =====================================================================

pub struct FishTokenizerRust {
    /// Maps byte sequence -> rank (for BPE merging)
    mergeable_ranks: HashMap<Vec<u8>, usize>,
    /// Maps rank -> byte sequence (inverse of mergeable_ranks, for future decode support)
    #[allow(dead_code)]
    rank_to_bytes: HashMap<usize, Vec<u8>>,
    /// Special token string -> token ID
    special_tokens: HashMap<String, usize>,
    /// The regex pattern for splitting text into words
    pattern: regex::Regex,
    /// Key token IDs
    pub semantic_begin_id: usize,
    pub im_end_id: usize,
    pub interleave_id: usize,
}

impl FishTokenizerRust {
    pub fn load(checkpoint_dir: &PathBuf) -> Self {
        // Load BPE merges from .tiktoken file
        let tiktoken_path = checkpoint_dir.join("tokenizer.tiktoken");
        let tiktoken_text = fs::read_to_string(&tiktoken_path)
            .unwrap_or_else(|e| panic!("Cannot read {}: {}", tiktoken_path.display(), e));

        let mut mergeable_ranks: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut rank_to_bytes: HashMap<usize, Vec<u8>> = HashMap::new();

        for line in tiktoken_text.lines() {
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 2 {
                continue;
            }
            let token_b64 = parts[0];
            let rank: usize = parts[1].parse().expect("bad rank");
            let token_bytes = if token_b64 == "=" {
                // Special case for empty token
                vec![]
            } else {
                base64::engine::general_purpose::STANDARD
                    .decode(token_b64)
                    .expect("bad base64")
            };
            rank_to_bytes.insert(rank, token_bytes.clone());
            mergeable_ranks.insert(token_bytes, rank);
        }

        println!("  Loaded {} BPE merges", mergeable_ranks.len());

        // Load special tokens
        let special_path = checkpoint_dir.join("special_tokens.json");
        let special_text = fs::read_to_string(&special_path)
            .unwrap_or_else(|e| panic!("Cannot read {}: {}", special_path.display(), e));
        let special_tokens: HashMap<String, usize> =
            serde_json::from_str(&special_text).expect("bad special_tokens.json");

        println!("  Loaded {} special tokens", special_tokens.len());

        let semantic_begin_id = *special_tokens
            .get("<|semantic:0|>")
            .expect("missing <|semantic:0|>");
        let im_end_id = *special_tokens
            .get("<|im_end|>")
            .expect("missing <|im_end|>");
        let interleave_id = *special_tokens
            .get("<|interleave|>")
            .expect("missing <|interleave|>");

        println!("  semantic_begin_id={}, im_end_id={}, interleave_id={}",
            semantic_begin_id, im_end_id, interleave_id);

        // Compile the regex pattern (simplified version of FISH_TIKTOKEN_PATTERN)
        // The full pattern uses Unicode properties (\p{P}, \p{L}, \p{N}) which
        // the `regex` crate supports.
        let pattern_str = [
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
            r"\p{P}",
            r"[^\r\n\p{L}\p{N}]?\p{L}+",
            r"\p{N}",
            r" ?[^\s\p{L}\p{N}]+[\r\n]*",
            r"\s*[\r\n]+",
            // Note: \s+(?!\S) doesn't work the same in Rust regex, simplified:
            r"\s+",
        ]
        .join("|");

        let pattern = regex::Regex::new(&pattern_str).expect("bad regex pattern");

        FishTokenizerRust {
            mergeable_ranks,
            rank_to_bytes,
            special_tokens,
            pattern,
            semantic_begin_id,
            im_end_id,
            interleave_id,
        }
    }

    /// Encode text to token IDs using BPE.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        if text.is_empty() {
            return vec![];
        }

        // Check if the entire text is a special token
        if let Some(&id) = self.special_tokens.get(text) {
            return vec![id];
        }

        let mut result = Vec::new();

        // Split text into words using the regex pattern
        for mat in self.pattern.find_iter(text) {
            let word = mat.as_str();
            let word_bytes = word.as_bytes();

            // Try to find the whole word as a single token first
            if let Some(&rank) = self.mergeable_ranks.get(word_bytes) {
                result.push(rank);
                continue;
            }

            // Otherwise, do BPE encoding
            let encoded = self.bpe_encode(word_bytes);
            result.extend(encoded);
        }

        result
    }

    /// BPE encode a single word (byte sequence) into token IDs.
    fn bpe_encode(&self, piece: &[u8]) -> Vec<usize> {
        if piece.len() == 1 {
            if let Some(&rank) = self.mergeable_ranks.get(piece) {
                return vec![rank];
            }
            // Fallback: unknown single byte
            return vec![];
        }

        // Start with each byte as a separate "part"
        // Each part is represented as a range [start, end) into the original piece
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();

        loop {
            if parts.len() == 1 {
                break;
            }

            // Find the pair with the lowest rank
            let mut min_rank = usize::MAX;
            let mut min_idx = usize::MAX;

            for i in 0..parts.len() - 1 {
                let merged = &piece[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.mergeable_ranks.get(merged) {
                    if rank < min_rank {
                        min_rank = rank;
                        min_idx = i;
                    }
                }
            }

            if min_idx == usize::MAX {
                break; // No more merges possible
            }

            // Merge the pair at min_idx
            let new_part = (parts[min_idx].0, parts[min_idx + 1].1);
            parts[min_idx] = new_part;
            parts.remove(min_idx + 1);
        }

        // Convert parts to token IDs
        let mut result = Vec::new();
        for (start, end) in &parts {
            let token = &piece[*start..*end];
            if let Some(&rank) = self.mergeable_ranks.get(token) {
                result.push(rank);
            }
            // If not found, skip (shouldn't happen with a complete BPE table)
        }

        result
    }
}

// =====================================================================
// Sampling functions
// =====================================================================

/// Sample from logits with temperature and top-p.
/// Matches Python logits_to_probs() order: rep_penalty -> top-p -> temperature -> softmax -> sample.
pub fn sample_logits(
    logits: &[f32],
    temperature: f32,
    _top_k: usize,
    top_p: f32,
    rng: &mut rand_chacha::ChaCha8Rng,
    previous_tokens: Option<&[usize]>,
) -> usize {
    let n = logits.len();

    // Step 1: Repetition penalty (same as Python)
    let rep_penalty: f32 = 1.5;
    let mut working = logits.to_vec();
    if let Some(prev) = previous_tokens {
        for &tok in prev {
            if tok < n {
                if working[tok] < 0.0 {
                    working[tok] *= rep_penalty;
                } else {
                    working[tok] /= rep_penalty;
                }
            }
        }
    }

    // Step 2: Top-P filtering on raw logits (BEFORE temperature, matching Python)
    // Sort by logit value descending
    let mut indexed: Vec<(usize, f32)> = working.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Softmax for cumulative probability calculation
    let max_val = indexed[0].1;
    let mut cum_probs: Vec<f32> = Vec::with_capacity(indexed.len());
    let mut exp_sum = 0.0f32;
    for &(_, v) in &indexed {
        exp_sum += (v - max_val).exp();
    }
    let mut cum = 0.0f32;
    for &(_, v) in &indexed {
        cum += (v - max_val).exp() / exp_sum;
        cum_probs.push(cum);
    }

    // Mask out tokens beyond top_p threshold (keep at least one)
    for i in 0..indexed.len() {
        if i > 0 && cum_probs[i - 1] > top_p {
            working[indexed[i].0] = f32::NEG_INFINITY;
        }
    }

    // Step 3: Temperature scaling (AFTER top-p, matching Python)
    for v in working.iter_mut() {
        if *v > f32::NEG_INFINITY {
            *v /= temperature.max(1e-5);
        }
    }

    // Step 4: Final softmax
    let max_val = working.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = working.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // Step 5: Sample using Gumbel trick (same as Python's multinomial_sample_one_no_sync)
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            let u: f32 = rng.gen_range(1e-10f32..1.0f32);
            let gumbel = p.ln() - (-u.ln()).ln();
            if gumbel > best_val {
                best_val = gumbel;
                best_idx = i;
            }
        }
    }

    best_idx
}

// =====================================================================
// Generate mode: end-to-end text-to-speech
// =====================================================================

pub struct GenerateConfig {
    pub export_dir: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub text: String,
    pub output: PathBuf,
    pub reference_codes_path: PathBuf,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub dump_chunks: bool,
    pub prosody_prefix: String,
    /// If set, run speculative decoding probe: capture draft output after this many layers
    /// and compare argmax against full model. 0 = disabled.
    pub draft_layers: usize,
    /// Override number of fast AR codebooks to generate (default 10). Lower = faster decode, coarser audio.
    pub num_codebooks_override: usize,
    /// Path to a cached reference KV state file. If present and valid, skip reference prefill.
    pub ref_cache: Option<PathBuf>,
    /// If set, skip this layer index in the fast AR transformer (for layer sensitivity testing).
    pub fast_skip_layer: Option<usize>,
}

// =====================================================================
// Text processing for speech
// =====================================================================

/// Split text into sentence chunks for independent generation.
/// Splits at: sentence-ending punctuation (.!?) and paragraph breaks (\n).
pub fn strip_inline_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // Bold ** or __
        if i + 1 < chars.len() && ((chars[i] == '*' && chars[i+1] == '*') || (chars[i] == '_' && chars[i+1] == '_')) {
            i += 2;
            continue;
        }
        // Italic * (single, between alphanumeric)
        if chars[i] == '*'
            && (i + 1 < chars.len() && chars[i+1].is_alphanumeric()
                || (i > 0 && chars[i-1].is_alphanumeric()))
        {
            i += 1;
            continue;
        }
        // Underscore between alphanumerics (code identifiers) -> space
        if chars[i] == '_' && i > 0 && i + 1 < chars.len()
            && chars[i-1].is_alphanumeric() && chars[i+1].is_alphanumeric()
        {
            out.push(' ');
            i += 1;
            continue;
        }
        // Standalone _ used as markdown italic
        if chars[i] == '_'
            && (i + 1 < chars.len() && chars[i+1].is_alphanumeric()
                || (i > 0 && chars[i-1].is_alphanumeric()))
        {
            i += 1;
            continue;
        }
        // Backtick code spans
        if chars[i] == '`' {
            i += 1;
            continue;
        }
        // Markdown link [text](url) -- keep text, drop url
        if chars[i] == '[' {
            if let Some(close_bracket) = chars[i..].iter().position(|&c| c == ']') {
                let abs_close = i + close_bracket;
                if abs_close + 1 < chars.len() && chars[abs_close + 1] == '(' {
                    let link_text: String = chars[i+1..abs_close].iter().collect();
                    out.push_str(&link_text);
                    if let Some(close_paren) = chars[abs_close+1..].iter().position(|&c| c == ')') {
                        i = abs_close + 1 + close_paren + 1;
                    } else {
                        i = abs_close + 2;
                    }
                    continue;
                }
            }
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // Pipe characters (tables) -> space
        if chars[i] == '|' {
            out.push(' ');
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

pub fn expand_code_for_speech(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        // File extension pattern: dot + 1-4 lowercase letters at word boundary
        // e.g. .js .py .rs .txt .md .json .wav .html .css .ts .tsx .ogg .mp3
        if chars[i] == '.' && i + 1 < chars.len() && chars[i+1].is_ascii_lowercase() {
            let ext_start = i + 1;
            let mut ext_end = ext_start;
            while ext_end < chars.len() && chars[ext_end].is_ascii_lowercase() && ext_end - ext_start < 5 {
                ext_end += 1;
            }
            let ext_len = ext_end - ext_start;
            // Must be at word boundary after extension (space, punct, end)
            let at_boundary = ext_end >= chars.len()
                || !chars[ext_end].is_alphanumeric();
            // Must follow an alphanumeric (part of filename) or be start of line
            let after_alnum = i > 0 && chars[i-1].is_alphanumeric();
            if ext_len >= 1 && ext_len <= 4 && at_boundary && after_alnum {
                let ext: String = chars[ext_start..ext_end].iter().collect();
                out.push_str(" dot ");
                out.push_str(&ext.to_uppercase());
                i = ext_end;
                continue;
            }
        }

        // Forward slash between alphanumerics (file paths) -> " slash "
        if chars[i] == '/' && i > 0 && i + 1 < chars.len()
            && chars[i-1].is_alphanumeric() && chars[i+1].is_alphanumeric()
        {
            out.push_str(" slash ");
            i += 1;
            continue;
        }

        // Hyphen between alphanumerics (code identifiers like sift-agent) -> space
        if chars[i] == '-' && i > 0 && i + 1 < chars.len()
            && chars[i-1].is_alphanumeric() && chars[i+1].is_alphanumeric()
        {
            out.push(' ');
            i += 1;
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }
    out
}

pub fn number_to_words(n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    const ONES: &[&str] = &[
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    fn chunk(n: u64) -> String {
        if n == 0 {
            return String::new();
        }
        if n < 20 {
            return ONES[n as usize].to_string();
        }
        if n < 100 {
            let t = TENS[(n / 10) as usize];
            let r = n % 10;
            if r == 0 { t.to_string() } else { format!("{}-{}", t, ONES[r as usize]) }
        } else {
            let h = ONES[(n / 100) as usize];
            let r = n % 100;
            if r == 0 {
                format!("{} hundred", h)
            } else {
                format!("{} hundred {}", h, chunk(r))
            }
        }
    }

    const SCALES: &[&str] = &["", "thousand", "million", "billion", "trillion"];
    let mut parts: Vec<String> = Vec::new();
    let mut remaining = n;
    let mut scale_idx = 0;
    while remaining > 0 && scale_idx < SCALES.len() {
        let group = remaining % 1000;
        if group > 0 {
            let w = chunk(group);
            if SCALES[scale_idx].is_empty() {
                parts.push(w);
            } else {
                parts.push(format!("{} {}", w, SCALES[scale_idx]));
            }
        }
        remaining /= 1000;
        scale_idx += 1;
    }
    parts.reverse();
    parts.join(" ")
}

pub fn year_to_words(n: u64) -> String {
    // 2000 -> "two thousand", 2001-2009 -> "two thousand one", etc.
    if n % 100 == 0 {
        let hi = n / 100;
        return format!("{} hundred", number_to_words(hi));
    }
    if (2000..2010).contains(&n) {
        return number_to_words(n);
    }
    // 2025 -> "twenty twenty-five", 1984 -> "nineteen eighty-four"
    let hi = n / 100;
    let lo = n % 100;
    format!("{} {}", number_to_words(hi), number_to_words(lo))
}

pub fn expand_numbers_for_speech(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(text.len() * 2);
    let mut i = 0;

    let is_word_boundary = |idx: usize| -> bool {
        idx >= len || !(chars[idx].is_alphanumeric() || chars[idx] == '_')
    };
    let was_word_boundary = |idx: usize| -> bool {
        idx == 0 || !(chars[idx - 1].is_alphanumeric() || chars[idx - 1] == '_')
    };

    while i < len {
        // --- $NUMBER patterns ---
        if chars[i] == '$' && i + 1 < len && chars[i + 1].is_ascii_digit() && was_word_boundary(i) {
            i += 1; // skip $
            // Parse the number (with optional commas)
            let mut num_str = String::new();
            while i < len && (chars[i].is_ascii_digit() || chars[i] == ',') {
                if chars[i] != ',' {
                    num_str.push(chars[i]);
                }
                i += 1;
            }
            // Check for optional decimal (e.g. $4.5M)
            let mut has_decimal = false;
            let mut decimal_str = String::new();
            if i < len && chars[i] == '.' && i + 1 < len && chars[i + 1].is_ascii_digit() {
                has_decimal = true;
                i += 1; // skip dot
                while i < len && chars[i].is_ascii_digit() {
                    decimal_str.push(chars[i]);
                    i += 1;
                }
            }
            // Check for K/M/B/T suffix
            let suffix_word = if i < len && is_word_boundary(i + 1) {
                match chars[i] {
                    'K' | 'k' => { i += 1; Some("thousand") }
                    'M' | 'm' => { i += 1; Some("million") }
                    'B' | 'b' => { i += 1; Some("billion") }
                    'T' | 't' => { i += 1; Some("trillion") }
                    _ => None,
                }
            } else {
                None
            };

            if let Ok(n) = num_str.parse::<u64>() {
                let words = if has_decimal && suffix_word.is_some() {
                    // "$4.5M" -> "four point five million"
                    format!("{} point {} {}", number_to_words(n), number_to_words(decimal_str.parse::<u64>().unwrap_or(0)), suffix_word.unwrap())
                } else if let Some(sw) = suffix_word {
                    format!("{} {}", number_to_words(n), sw)
                } else {
                    number_to_words(n)
                };
                out.push_str(&words);
                out.push_str(" dollars");
            }
            continue;
        }

        // --- Y1, Y2, etc. (year abbreviation) ---
        if chars[i] == 'Y' && i + 1 < len && chars[i + 1].is_ascii_digit() && was_word_boundary(i) {
            let start = i + 1;
            let mut end = start;
            while end < len && chars[end].is_ascii_digit() && end - start < 2 {
                end += 1;
            }
            if end > start && is_word_boundary(end) {
                let num: u64 = chars[start..end].iter().collect::<String>().parse().unwrap_or(0);
                out.push_str("year ");
                out.push_str(&number_to_words(num));
                i = end;
                continue;
            }
        }

        // --- Standalone numbers ---
        if chars[i].is_ascii_digit() && was_word_boundary(i) {
            // Accumulate digits and commas
            let start = i;
            let mut num_str = String::new();
            let mut raw = String::new();
            let mut valid_commas = true;
            while i < len && (chars[i].is_ascii_digit() || chars[i] == ',') {
                raw.push(chars[i]);
                if chars[i] != ',' {
                    num_str.push(chars[i]);
                }
                i += 1;
            }
            // Trailing comma is punctuation, not part of number
            if raw.ends_with(',') {
                i -= 1;
                raw.pop();
                // re-parse without trailing comma
                num_str.clear();
                for c in raw.chars() {
                    if c != ',' { num_str.push(c); }
                }
            }
            // Validate comma grouping (reject "1,00" but accept "1,000")
            if raw.contains(',') {
                let parts: Vec<&str> = raw.split(',').collect();
                for (pi, part) in parts.iter().enumerate() {
                    if pi == 0 {
                        if part.is_empty() || part.len() > 3 { valid_commas = false; }
                    } else if part.len() != 3 {
                        valid_commas = false;
                    }
                }
                if !valid_commas {
                    // Not a grouped number -- emit raw text
                    out.push_str(&raw);
                    continue;
                }
            }

            // Check for decimal
            let mut has_decimal = false;
            let mut decimal_str = String::new();
            if i < len && chars[i] == '.' && i + 1 < len && chars[i + 1].is_ascii_digit() {
                has_decimal = true;
                i += 1; // skip dot
                while i < len && chars[i].is_ascii_digit() {
                    decimal_str.push(chars[i]);
                    i += 1;
                }
            }

            // Check for K/M/B/T suffix
            let suffix_word = if i < len && is_word_boundary(i + 1) {
                match chars[i] {
                    'K' | 'k' => { i += 1; Some("thousand") }
                    'M' | 'm' => { i += 1; Some("million") }
                    'B' | 'b' => { i += 1; Some("billion") }
                    'T' | 't' => { i += 1; Some("trillion") }
                    _ => None,
                }
            } else {
                None
            };

            // Check for % suffix
            let has_percent = if suffix_word.is_none() && i < len && chars[i] == '%' {
                i += 1;
                true
            } else {
                false
            };

            if !is_word_boundary(i) {
                // Not a standalone number (e.g. "abc123def") -- emit raw
                out.push_str(&chars[start..i].iter().collect::<String>());
                continue;
            }

            if let Ok(n) = num_str.parse::<u64>() {
                let words = if has_decimal && suffix_word.is_some() {
                    format!("{} point {} {}", number_to_words(n), number_to_words(decimal_str.parse::<u64>().unwrap_or(0)), suffix_word.unwrap())
                } else if let Some(sw) = suffix_word {
                    format!("{} {}", number_to_words(n), sw)
                } else if !has_decimal && n >= 1900 && n <= 2099 && num_str.len() == 4 && !raw.contains(',') {
                    // Year-like 4-digit number
                    year_to_words(n)
                } else if has_decimal {
                    // "3.14" -> "three point one four"
                    let digit_words: Vec<&str> = decimal_str.chars().map(|c| {
                        match c {
                            '0' => "zero", '1' => "one", '2' => "two", '3' => "three",
                            '4' => "four", '5' => "five", '6' => "six", '7' => "seven",
                            '8' => "eight", '9' => "nine", _ => "",
                        }
                    }).collect();
                    format!("{} point {}", number_to_words(n), digit_words.join(" "))
                } else {
                    number_to_words(n)
                };

                if has_percent {
                    out.push_str(&words);
                    out.push_str(" percent");
                } else {
                    out.push_str(&words);
                }
            } else {
                // Number too large for u64 -- emit raw
                out.push_str(&chars[start..i].iter().collect::<String>());
            }
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Sentinel character marking a comma-origin sentence split.
/// split_comma_heavy replaces every 2nd comma with this; chunk_text splits on it
/// and assigns ChunkBoundary::Comma instead of Sentence.
pub const COMMA_SPLIT_SENTINEL: char = '\x01';

/// Sentences longer than this with 0 or 1 commas get force-split.
/// Below this threshold the model handles single-sentence chunks reliably;
/// above it, the model often emits <im_end> early and truncates the audio.
const LONG_SENTENCE_THRESHOLD: usize = 140;

/// Minimum length (in chars) of either half after a force-split, so we don't
/// produce stub chunks like "and X." from a slightly-too-long sentence.
const MIN_SPLIT_HALF: usize = 30;

/// In sentences with more than one comma, replace every 2nd comma with the sentinel.
/// e.g. "so, if i say this, then this, then this, all after this."
///    -> "so, if i say this\x01 then this, then this\x01 all after this."
///
/// Long sentences (>140 chars) with 0 or 1 commas also get force-split:
///   - 1 comma  -> split at the comma
///   - 0 commas -> split before " and " / " but " closest to the midpoint
/// (Both halves must be >=30 chars; otherwise the sentence passes through whole.)
pub fn split_comma_heavy(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut sentence_start = 0;
    let mut i = 0;

    while i <= chars.len() {
        let is_end = if i == chars.len() {
            true
        } else if chars[i] == '!' || chars[i] == '?' {
            true
        } else if chars[i] == '.' {
            // Don't treat decimal points (e.g. "4.6") as sentence boundaries.
            !(i > 0 && i + 1 < chars.len()
              && chars[i - 1].is_ascii_digit() && chars[i + 1].is_ascii_digit())
        } else {
            false
        };

        if is_end {
            let sentence = &chars[sentence_start..i];
            let comma_count = sentence.iter().filter(|&&c| c == ',').count();
            let is_long = sentence.len() > LONG_SENTENCE_THRESHOLD;

            if comma_count > 1 {
                let mut nth = 0;
                for &c in sentence {
                    if c == ',' {
                        if nth % 2 == 1 {
                            result.push(COMMA_SPLIT_SENTINEL);
                        } else {
                            result.push(',');
                        }
                        nth += 1;
                    } else {
                        result.push(c);
                    }
                }
            } else if is_long && comma_count <= 1 {
                // Long sentence with 0 or 1 commas: pick the best split point
                // among the (optional) comma and any " and " / " but ", closest
                // to the midpoint with both halves >= MIN_SPLIT_HALF chars.
                if let Some((split_idx, replace_len)) = find_long_sentence_split(sentence) {
                    let mut j = 0;
                    while j < sentence.len() {
                        if j == split_idx {
                            result.push(COMMA_SPLIT_SENTINEL);
                            j += replace_len; // skip the replaced char(s) (comma, or leading space of conjunction)
                        } else {
                            result.push(sentence[j]);
                            j += 1;
                        }
                    }
                } else {
                    for &c in sentence {
                        result.push(c);
                    }
                }
            } else {
                for &c in sentence {
                    result.push(c);
                }
            }

            if i < chars.len() {
                result.push(chars[i]);
            }
            sentence_start = i + 1;
        }
        i += 1;
    }

    result
}

/// Find the best split point in a long sentence with 0 or 1 commas.
/// Considers (a) the single comma if any, (b) " and ", (c) " but ".
/// Picks the candidate closest to the midpoint where both halves are
/// at least MIN_SPLIT_HALF chars.
///
/// Returns Some((index_to_replace, replace_len)) where `index_to_replace`
/// is the position in `sentence` of the char(s) the sentinel will replace,
/// and `replace_len` is how many chars to consume (1 for comma, 1 for the
/// leading space of " and "/" but " — the trailing space of the conjunction
/// stays so that "and"/"but" is preserved at the start of the next chunk).
fn find_long_sentence_split(sentence: &[char]) -> Option<(usize, usize)> {
    let len = sentence.len();
    let mid = len / 2;
    let conjunctions: [&[char]; 2] = [
        &[' ', 'a', 'n', 'd', ' '],
        &[' ', 'b', 'u', 't', ' '],
    ];

    // Track the candidate closest to the midpoint.
    let mut best: Option<(usize, usize, usize)> = None; // (distance, index, replace_len)

    let mut consider = |idx: usize, replace_len: usize, best: &mut Option<(usize, usize, usize)>| {
        // After the split: left = sentence[..idx], right = sentence[idx + replace_len ..]
        // Trim leading space on the right side for the length check (chunker trims anyway).
        let left_len = idx;
        let mut right_start = idx + replace_len;
        while right_start < len && sentence[right_start] == ' ' {
            right_start += 1;
        }
        let right_len = len - right_start;
        if left_len >= MIN_SPLIT_HALF && right_len >= MIN_SPLIT_HALF {
            let dist = if idx > mid { idx - mid } else { mid - idx };
            if best.map_or(true, |(d, _, _)| dist < d) {
                *best = Some((dist, idx, replace_len));
            }
        }
    };

    // (a) The single comma, if any.
    for (i, &c) in sentence.iter().enumerate() {
        if c == ',' {
            consider(i, 1, &mut best);
        }
    }

    // (b)/(c) Conjunctions: replace the leading space only, so "and"/"but"
    // starts the next chunk.
    for conj in conjunctions.iter() {
        let conj_len = conj.len();
        if len < conj_len {
            continue;
        }
        let mut i = 0;
        while i + conj_len <= len {
            let mut matches = true;
            for k in 0..conj_len {
                if sentence[i + k] != conj[k] {
                    matches = false;
                    break;
                }
            }
            if matches {
                consider(i, 1, &mut best);
            }
            i += 1;
        }
    }

    best.map(|(_, idx, rl)| (idx, rl))
}

pub fn sanitize_for_speech(text: &str) -> String {
    let mut result = String::with_capacity(text.len());

    // Process line by line
    for line in text.lines() {
        let trimmed = line.trim();

        // Skip horizontal rules (---, ***, ___)
        if (trimmed.chars().all(|c| c == '-' || c == ' ') && trimmed.matches('-').count() >= 3)
            || (trimmed.chars().all(|c| c == '*' || c == ' ') && trimmed.matches('*').count() >= 3)
            || (trimmed.chars().all(|c| c == '_' || c == ' ') && trimmed.matches('_').count() >= 3)
        {
            continue;
        }

        // Skip code fence lines (``` or ~~~)
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            continue;
        }

        // Strip heading markers and add comma for speech pause
        let processed = if trimmed.starts_with('#') {
            let content = trimmed.trim_start_matches('#').trim();
            if content.is_empty() {
                continue;
            }
            // Strip inline markdown from heading content too
            let clean_heading = strip_inline_markdown(content);
            if clean_heading.ends_with('.') || clean_heading.ends_with('!') || clean_heading.ends_with('?') || clean_heading.ends_with(',') {
                clean_heading
            } else {
                format!("{},", clean_heading)
            }
        } else {
            trimmed.to_string()
        };

        if processed.is_empty() {
            result.push('\n');
            continue;
        }

        // Strip markdown inline formatting
        let out = strip_inline_markdown(&processed);

        // Expand file paths and code identifiers for speech
        let spoken = expand_code_for_speech(&out);

        // Expand numbers, currencies, percentages for speech
        let spoken = expand_numbers_for_speech(&spoken);

        // Final pass: remove non-speech characters.
        // Keep: letters, digits, basic punctuation (.,:;!?'"()-), whitespace, em/en dash
        let cleaned: String = spoken.chars().filter(|&c| {
            c.is_alphanumeric()
                || c.is_whitespace()
                || ".,:;!?'\"()-&".contains(c)
                || c == '\u{2014}' // em dash
                || c == '\u{2013}' // en dash
                || c == '\u{2018}' || c == '\u{2019}' // smart single quotes
                || c == '\u{201C}' || c == '\u{201D}' // smart double quotes
        }).collect();

        // Collapse multiple spaces
        let mut final_line = String::with_capacity(cleaned.len());
        let mut prev_space = false;
        for c in cleaned.chars() {
            if c == ' ' {
                if !prev_space {
                    final_line.push(c);
                }
                prev_space = true;
            } else {
                final_line.push(c);
                prev_space = false;
            }
        }

        let final_trimmed = split_comma_heavy(final_line.trim());
        if !final_trimmed.is_empty() {
            result.push_str(&final_trimmed);
            result.push('\n');
        } else {
            result.push('\n');
        }
    }

    result
}

/// What kind of boundary precedes a chunk -- determines inter-chunk silence.
/// Single source of truth for all silence gaps (generate, stream, serve.py).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChunkBoundary {
    /// First chunk -- no preceding silence.
    Start,
    /// Split at comma (via split_comma_heavy). 0.1s silence.
    Comma,
    /// Split at sentence-ending punctuation (.!?). 0.3s silence.
    Sentence,
    /// Split at newline / paragraph break. 0.5s silence.
    Newline,
}

impl ChunkBoundary {
    /// Silence duration in seconds before this chunk.
    pub fn silence_s(self) -> f64 {
        match self {
            ChunkBoundary::Start => 0.0,
            ChunkBoundary::Comma => 0.1,
            ChunkBoundary::Sentence => 0.3,
            ChunkBoundary::Newline => 0.5,
        }
    }

    pub fn silence_samples(self, sample_rate: f64) -> usize {
        (self.silence_s() * sample_rate) as usize
    }

    pub fn tag(self) -> &'static str {
        match self {
            ChunkBoundary::Start => "start",
            ChunkBoundary::Comma => "comma",
            ChunkBoundary::Sentence => "sentence",
            ChunkBoundary::Newline => "newline",
        }
    }
}

pub fn chunk_text(text: &str) -> Vec<(String, ChunkBoundary)> {
    // Split into paragraphs on newlines first, then split sentences within each paragraph.
    // Newline boundaries are always preserved as chunk boundaries (they produce pauses).
    // Quote-aware: don't split on sentence-ending punctuation inside quoted strings.

    // Track boundary type for each sentence within a paragraph.
    // Sentences produced by split_comma_heavy (period replacing comma) get Comma boundary.
    let mut paragraphs: Vec<Vec<(String, ChunkBoundary)>> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            paragraphs.push(Vec::new());
            continue;
        }

        let mut sentences: Vec<(String, ChunkBoundary)> = Vec::new();
        let mut current = String::new();
        let chars: Vec<char> = trimmed.chars().collect();
        let mut in_quote = false;
        let mut i = 0;
        while i < chars.len() {
            // Sentinel from split_comma_heavy: split here with Comma boundary
            if chars[i] == COMMA_SPLIT_SENTINEL {
                let t = current.trim().to_string();
                if !t.is_empty() {
                    sentences.push((t, ChunkBoundary::Comma));
                }
                current.clear();
                // Consume trailing space after sentinel
                if i + 1 < chars.len() && chars[i + 1] == ' ' {
                    i += 1;
                }
                i += 1;
                continue;
            }

            current.push(chars[i]);

            // Track quote context (double quotes only -- single quotes are ambiguous with apostrophes)
            if chars[i] == '"' {
                in_quote = !in_quote;
            }

            // Split on sentence-ending punctuation, but only outside quotes.
            // Allow ." and ?' etc. to close the quote before splitting.
            if (chars[i] == '.' || chars[i] == '!' || chars[i] == '?') && !in_quote {
                let next = if i + 1 < chars.len() { Some(chars[i + 1]) } else { None };
                let should_split = match next {
                    None => true,
                    Some(' ') => true,
                    Some('"') | Some('\'') => true,
                    _ => false,
                };
                if should_split {
                    // Consume trailing closing quote so it stays with this chunk
                    if let Some('"') | Some('\'') = next {
                        i += 1;
                        current.push(chars[i]);
                        in_quote = false; // quote closed
                        // Also consume trailing space after the closing quote
                        if i + 1 < chars.len() && chars[i + 1] == ' ' {
                            i += 1;
                        }
                    } else if let Some(' ') = next {
                        i += 1; // consume trailing space
                    }
                    let t = current.trim().to_string();
                    if !t.is_empty() {
                        sentences.push((t, ChunkBoundary::Sentence));
                    }
                    current.clear();
                }
            }
            i += 1;
        }
        if !current.trim().is_empty() {
            sentences.push((current.trim().to_string(), ChunkBoundary::Sentence));
        }
        paragraphs.push(sentences);
    }

    // Flatten: every sentence is its own chunk.
    // First chunk of each paragraph (except the very first) gets Newline boundary.
    let mut result: Vec<(String, ChunkBoundary)> = Vec::new();
    let mut is_first = true;
    for sentences in &paragraphs {
        let mut is_first_in_para = true;
        for (s, boundary) in sentences {
            if !s.is_empty() {
                let b = if is_first {
                    is_first = false;
                    ChunkBoundary::Start
                } else if is_first_in_para {
                    ChunkBoundary::Newline
                } else {
                    *boundary
                };
                result.push((s.clone(), b));
                is_first_in_para = false;
            }
        }
    }

    result
}
