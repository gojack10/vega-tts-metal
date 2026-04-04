use byteorder::{LittleEndian, ReadBytesExt};
use half::{bf16, f16};
use half::slice::HalfFloatSliceExt;
use half::vec::HalfFloatVecExt;
use ndarray::{Array1, Array2};
use ndarray_npy::ReadNpyExt;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::RwLock;
use std::time::Instant;

// --- Manifest types ---

#[derive(Deserialize, Debug, Clone)]
pub struct TensorInfo {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: u64,
    pub size_bytes: u64,
}

// --- Binary format reader ---

pub struct BinHeader {
    pub num_tensors: u32,
}

pub struct BinTensorEntry {
    pub name: String,
    pub shape: Vec<u32>,
    pub dtype: u8,
    pub offset: u64,
}

pub fn read_bin_header(r: &mut impl Read) -> BinHeader {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).expect("failed to read magic");
    assert_eq!(&magic, b"FISH", "bad magic: expected FISH");

    let version = r.read_u32::<LittleEndian>().expect("failed to read version");
    assert_eq!(version, 1, "unsupported version: {}", version);

    let num_tensors = r.read_u32::<LittleEndian>().expect("failed to read num_tensors");
    BinHeader { num_tensors }
}

pub fn read_bin_index(r: &mut impl Read, num_tensors: u32) -> Vec<BinTensorEntry> {
    let mut entries = Vec::with_capacity(num_tensors as usize);
    for _ in 0..num_tensors {
        let name_len = r.read_u32::<LittleEndian>().expect("name_len") as usize;
        let mut name_buf = vec![0u8; name_len];
        r.read_exact(&mut name_buf).expect("name bytes");
        let name = String::from_utf8(name_buf).expect("tensor name not utf8");

        let ndim = r.read_u32::<LittleEndian>().expect("ndim") as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(r.read_u32::<LittleEndian>().expect("shape dim"));
        }

        let dtype = r.read_u8().expect("dtype");
        let offset = r.read_u64::<LittleEndian>().expect("offset");

        entries.push(BinTensorEntry {
            name,
            shape,
            dtype,
            offset,
        });
    }
    entries
}

/// Read f32 data from a .bin file at the given byte offset, return as Vec<f32>.
pub fn read_f32_tensor(path: &PathBuf, data_offset: u64, num_elements: usize) -> Vec<f32> {
    let file = fs::File::open(path).expect("failed to open bin file for f32 tensor read");
    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(data_offset))
        .expect("seek failed");

    let mut data = vec![0.0f32; num_elements];
    for v in data.iter_mut() {
        *v = reader
            .read_f32::<LittleEndian>()
            .expect("failed to read f32 element");
    }
    data
}

/// Read bf16 data from model.bin at the given byte offset, return as Vec<f32>.
pub fn read_bf16_tensor(path: &PathBuf, data_offset: u64, num_elements: usize) -> Vec<f32> {
    let file = fs::File::open(path).expect("failed to open model.bin for tensor read");
    let mut reader = BufReader::new(file);
    reader
        .seek(SeekFrom::Start(data_offset))
        .expect("seek failed");

    let mut buf = vec![0u8; num_elements * 2];
    reader
        .read_exact(&mut buf)
        .expect("failed to read tensor data");

    bf16_bytes_to_f32_vec(&buf)
}

/// Convert raw bf16 bytes (2 bytes per element, little-endian) to f32 Vec.
/// Used for creating f32 weight copies for cblas_sgemm during prefill.
/// Parallelized with rayon — each core converts a 256K-element chunk.
pub fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let num_elements = bytes.len() / 2;
    let mut result = vec![0.0f32; num_elements];
    const CHUNK_ELEMS: usize = 256 * 1024;
    result
        .par_chunks_mut(CHUNK_ELEMS)
        .enumerate()
        .for_each(|(i, out)| {
            let byte_start = i * CHUNK_ELEMS * 2;
            let in_bytes = &bytes[byte_start..byte_start + out.len() * 2];
            for (j, c) in in_bytes.chunks_exact(2).enumerate() {
                out[j] = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        });
    result
}

/// Read a float32 .npy file into a flat Vec<f32>.
pub fn read_f32_npy(path: &PathBuf) -> Vec<f32> {
    let file = fs::File::open(path)
        .unwrap_or_else(|e| panic!("cannot open {}: {}", path.display(), e));
    let reader = BufReader::new(file);
    // Try reading as different shapes
    let arr: ndarray::ArrayD<f32> = ndarray::ArrayD::<f32>::read_npy(reader)
        .unwrap_or_else(|e| panic!("failed to parse npy {}: {}", path.display(), e));
    arr.into_raw_vec()
}

/// Read a float32 .npy file into Array2<f32> with known shape.
pub fn read_f32_npy_2d(path: &PathBuf, rows: usize, cols: usize) -> Array2<f32> {
    let data = read_f32_npy(path);
    assert_eq!(
        data.len(),
        rows * cols,
        "npy size {} != expected {}x{}={}",
        data.len(),
        rows,
        cols,
        rows * cols
    );
    Array2::from_shape_vec((rows, cols), data).expect("reshape failed")
}

/// Read an int64 .npy file into a Vec<i64>.
pub fn read_i64_npy(path: &PathBuf) -> Vec<i64> {
    let file = fs::File::open(path)
        .unwrap_or_else(|e| panic!("cannot open {}: {}", path.display(), e));
    let reader = BufReader::new(file);
    let arr: ndarray::ArrayD<i64> = ndarray::ArrayD::<i64>::read_npy(reader)
        .unwrap_or_else(|e| panic!("failed to parse npy {}: {}", path.display(), e));
    arr.into_raw_vec()
}

// =====================================================================
// Model weight loader
// =====================================================================

pub struct ModelBin {
    pub file: std::fs::File,
    pub data_section_offset: u64,
    pub manifest: HashMap<String, TensorInfo>,
}

impl ModelBin {
    pub fn open(export_dir: &PathBuf) -> Self {
        let model_path = export_dir.join("model.bin");
        let model_file = fs::File::open(&model_path).expect("cannot open model.bin");
        let mut reader = BufReader::new(model_file);

        let header = read_bin_header(&mut reader);
        let _index = read_bin_index(&mut reader, header.num_tensors);
        let data_section_offset = reader.stream_position().expect("stream_position");

        let manifest_path = export_dir.join("weights_manifest.json");
        let manifest_text =
            fs::read_to_string(&manifest_path).expect("cannot read weights_manifest.json");
        let manifest: HashMap<String, TensorInfo> =
            serde_json::from_str(&manifest_text).expect("bad manifest json");

        println!(
            "Loaded model.bin: {} tensors, data starts at byte {}",
            manifest.len(),
            data_section_offset,
        );

        // Re-open for pread — single file handle, no per-tensor open/seek/close overhead
        let file = fs::File::open(&model_path).expect("cannot reopen model.bin for pread");

        ModelBin { file, data_section_offset, manifest }
    }

    /// Create a second ModelBin sharing the same manifest but with an independent file handle.
    /// Allows concurrent reads from separate threads without contending on a single fd.
    pub fn clone_handle(&self) -> Self {
        let file = self.file.try_clone().expect("clone model.bin file handle");
        ModelBin { file, data_section_offset: self.data_section_offset, manifest: self.manifest.clone() }
    }

    /// pread raw bytes from model.bin at the given offset
    pub fn pread_bytes(&self, offset: u64, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        self.file.read_exact_at(&mut buf, offset).expect("pread failed");
        buf
    }

    /// pread a named bf16 tensor into a pre-allocated buffer (no alloc/dealloc overhead)
    pub fn pread_into(&self, name: &str, buf: &mut [u8]) {
        let info = self.manifest.get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        let byte_len = info.shape.iter().product::<usize>() * 2;
        assert_eq!(buf.len(), byte_len, "pread_into buffer size mismatch for {}: {} vs {}", name, buf.len(), byte_len);
        let abs_offset = self.data_section_offset + info.offset;
        self.file.read_exact_at(buf, abs_offset).expect("pread_into failed");
    }

    /// Get (absolute_offset, num_elements, shape) for a tensor
    pub fn tensor_meta(&self, name: &str) -> (u64, usize, Vec<usize>) {
        let info = self.manifest.get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        let n: usize = info.shape.iter().product();
        (self.data_section_offset + info.offset, n, info.shape.clone())
    }

    /// Slice raw bf16 bytes from a pre-read bulk buffer
    pub fn slice_raw_bf16<'a>(&self, bulk: &'a [u8], bulk_start: u64, name: &str) -> (&'a [u8], Vec<usize>) {
        let (abs_off, n, shape) = self.tensor_meta(name);
        let rel = (abs_off - bulk_start) as usize;
        let byte_len = n * 2;
        (&bulk[rel..rel + byte_len], shape)
    }

    /// Slice and convert a 1D tensor from a pre-read bulk buffer
    pub fn slice_1d(&self, bulk: &[u8], bulk_start: u64, name: &str) -> Array1<f32> {
        let (bytes, shape) = self.slice_raw_bf16(bulk, bulk_start, name);
        assert_eq!(shape.len(), 1, "{} is not 1D: {:?}", name, shape);
        Array1::from(bf16_bytes_to_f32_vec(bytes))
    }

    /// Load a 1D tensor as Vec<f32>
    pub fn load_1d(&self, name: &str) -> Array1<f32> {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        assert_eq!(info.shape.len(), 1, "{} is not 1D: {:?}", name, info.shape);
        let n = info.shape[0];
        let abs_offset = self.data_section_offset + info.offset;
        let buf = self.pread_bytes(abs_offset, n * 2);
        Array1::from(bf16_bytes_to_f32_vec(&buf))
    }

    /// Load raw bf16 bytes for a tensor (for GPU upload).
    /// Returns (raw_bytes, shape).
    pub fn load_raw_bf16(&self, name: &str) -> (Vec<u8>, Vec<usize>) {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        let num_elements: usize = info.shape.iter().product();
        let abs_offset = self.data_section_offset + info.offset;
        let buf = self.pread_bytes(abs_offset, num_elements * 2);
        (buf, info.shape.clone())
    }

    /// Load a 2D tensor as Array2<f32>
    pub fn load_2d(&self, name: &str) -> Array2<f32> {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("tensor '{}' not found in manifest", name));
        assert_eq!(info.shape.len(), 2, "{} is not 2D: {:?}", name, info.shape);
        let rows = info.shape[0];
        let cols = info.shape[1];
        let n = rows * cols;
        let abs_offset = self.data_section_offset + info.offset;
        let buf = self.pread_bytes(abs_offset, n * 2);
        Array2::from_shape_vec((rows, cols), bf16_bytes_to_f32_vec(&buf)).expect("reshape failed")
    }
}

// =====================================================================
// Codec binary weight loader (f32 format)
// =====================================================================

pub struct CodecBin {
    pub bin_path: PathBuf,
    pub data_section_offset: u64,
    pub manifest: HashMap<String, TensorInfo>,
    /// f16 weight cache: stores tensors in half precision to halve memory footprint.
    /// On cache hit, converts f16 -> f32 for BLAS (avoids disk I/O).
    /// Thread-safe via RwLock for pipelined DAC on background threads.
    pub f16_cache: RwLock<HashMap<String, (Vec<f16>, Vec<usize>)>>,
}

impl CodecBin {
    pub fn open(export_dir: &PathBuf) -> Self {
        let bin_path = export_dir.join("codec.bin");
        let bin_file = fs::File::open(&bin_path).expect("cannot open codec.bin");
        let mut reader = BufReader::new(bin_file);

        let header = read_bin_header(&mut reader);
        let _index = read_bin_index(&mut reader, header.num_tensors);
        let data_section_offset = reader.stream_position().expect("stream_position");

        let manifest_path = export_dir.join("codec_manifest.json");
        let manifest_text =
            fs::read_to_string(&manifest_path).expect("cannot read codec_manifest.json");
        let manifest: HashMap<String, TensorInfo> =
            serde_json::from_str(&manifest_text).expect("bad manifest json");

        println!(
            "Loaded codec.bin: {} tensors, data starts at byte {}",
            manifest.len(),
            data_section_offset
        );

        CodecBin {
            bin_path,
            data_section_offset,
            manifest,
            f16_cache: RwLock::new(HashMap::new()),
        }
    }

    /// Load a flat tensor as Vec<f32> with arbitrary shape.
    /// Uses the f16 weight cache: first access reads from disk and caches in f16,
    /// subsequent accesses convert cached f16 -> f32 (no I/O).
    /// The f16 storage halves memory footprint and improves CPU cache behavior.
    pub fn load_flat(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        // Fast path: check cache (read lock)
        {
            let cache = self.f16_cache.read().unwrap();
            if let Some((f16_data, shape)) = cache.get(name) {
                // Bulk f16 -> f32 conversion (SIMD-optimized in half crate)
                let mut f32_data = vec![0.0f32; f16_data.len()];
                f16_data.convert_to_f32_slice(&mut f32_data);
                return (f32_data, shape.clone());
            }
        }

        // Slow path: read from disk, cache as f16
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("codec tensor '{}' not found in manifest", name));
        let num_elements: usize = info.shape.iter().product();
        let abs_offset = self.data_section_offset + info.offset;
        let f32_data: Vec<f32> = if info.dtype == "f32" {
            read_f32_tensor(&self.bin_path, abs_offset, num_elements)
        } else if info.dtype == "bf16" {
            read_bf16_tensor(&self.bin_path, abs_offset, num_elements)
        } else {
            panic!("unsupported dtype '{}' for {}", info.dtype, name);
        };

        // Store in cache as f16 (bulk SIMD-optimized conversion)
        let f16_data: Vec<f16> = Vec::from_f32_slice(&f32_data);
        let shape = info.shape.clone();
        {
            let mut cache = self.f16_cache.write().unwrap();
            cache.insert(name.to_string(), (f16_data, shape.clone()));
        }

        (f32_data, shape)
    }

    /// Load a flat tensor directly from disk, bypassing the f16 cache.
    /// Used for paths where f16 precision loss is not acceptable or caching is unwanted.
    #[allow(dead_code)]
    pub fn load_flat_uncached(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let info = self
            .manifest
            .get(name)
            .unwrap_or_else(|| panic!("codec tensor '{}' not found in manifest", name));
        let num_elements: usize = info.shape.iter().product();
        let abs_offset = self.data_section_offset + info.offset;
        let data: Vec<f32> = if info.dtype == "f32" {
            read_f32_tensor(&self.bin_path, abs_offset, num_elements)
        } else if info.dtype == "bf16" {
            read_bf16_tensor(&self.bin_path, abs_offset, num_elements)
        } else {
            panic!("unsupported dtype '{}' for {}", info.dtype, name);
        };
        (data, info.shape.clone())
    }

    /// Load a 1D tensor (or squeeze a tensor whose non-trivial dim is 1D, e.g. [1, C, 1] -> [C])
    pub fn load_1d(&self, name: &str) -> Vec<f32> {
        let (data, shape) = self.load_flat(name);
        // Allow shapes like [C], [1, C, 1], [C, 1, 1], etc.
        let non_one_dims: Vec<usize> = shape.iter().filter(|&&d| d != 1).cloned().collect();
        if non_one_dims.len() > 1 {
            panic!("{} cannot be squeezed to 1D: {:?}", name, shape);
        }
        data
    }

    /// Load a 2D tensor as flat Vec<f32> with (rows, cols)
    pub fn load_2d(&self, name: &str) -> (Vec<f32>, usize, usize) {
        let (data, shape) = self.load_flat(name);
        assert_eq!(shape.len(), 2, "{} is not 2D: {:?}", name, shape);
        (data, shape[0], shape[1])
    }

    /// Load a 3D tensor as flat Vec<f32> with (d0, d1, d2)
    pub fn load_3d(&self, name: &str) -> (Vec<f32>, usize, usize, usize) {
        let (data, shape) = self.load_flat(name);
        assert_eq!(shape.len(), 3, "{} is not 3D: {:?}", name, shape);
        (data, shape[0], shape[1], shape[2])
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.manifest.contains_key(name)
    }

    pub fn tensor_shape(&self, name: &str) -> Vec<usize> {
        self.manifest
            .get(name)
            .unwrap_or_else(|| panic!("codec tensor '{}' not found", name))
            .shape
            .clone()
    }

    /// Eagerly load all DAC decoder weights into the f16 cache.
    /// Call once at startup to eliminate disk I/O during decode.
    /// Returns (num_tensors_cached, total_f16_bytes).
    pub fn warmup_dac_cache(&self) -> (usize, usize) {
        let warmup_start = Instant::now();
        let mut names: Vec<String> = Vec::new();

        // Quantizer codebook + out_proj weights
        names.push("quantizer.semantic_quantizer.quantizers.0.codebook.weight".to_string());
        names.push("quantizer.semantic_quantizer.quantizers.0.out_proj.weight".to_string());
        names.push("quantizer.semantic_quantizer.quantizers.0.out_proj.bias".to_string());
        for cb in 0..9 {
            names.push(format!("quantizer.quantizer.quantizers.{}.codebook.weight", cb));
            names.push(format!("quantizer.quantizer.quantizers.{}.out_proj.weight", cb));
            names.push(format!("quantizer.quantizer.quantizers.{}.out_proj.bias", cb));
        }

        // Post-module transformer (8 layers)
        for layer in 0..8 {
            let lp = format!("quantizer.post_module.layers.{}", layer);
            names.push(format!("{}.attention_norm.weight", lp));
            names.push(format!("{}.attention.wqkv.weight", lp));
            names.push(format!("{}.attention.wo.weight", lp));
            names.push(format!("{}.attention_layer_scale.gamma", lp));
            names.push(format!("{}.ffn_norm.weight", lp));
            names.push(format!("{}.feed_forward.w1.weight", lp));
            names.push(format!("{}.feed_forward.w3.weight", lp));
            names.push(format!("{}.feed_forward.w2.weight", lp));
            names.push(format!("{}.ffn_layer_scale.gamma", lp));
        }
        names.push("quantizer.post_module.norm.weight".to_string());

        // Quantizer upsample (2 stages)
        for stage in 0..2 {
            let prefix = format!("quantizer.upsample.{}", stage);
            names.push(format!("{}.0.conv.weight", prefix));
            names.push(format!("{}.0.conv.bias", prefix));
            names.push(format!("{}.1.dwconv.conv.weight", prefix));
            names.push(format!("{}.1.dwconv.conv.bias", prefix));
            names.push(format!("{}.1.norm.weight", prefix));
            names.push(format!("{}.1.norm.bias", prefix));
            names.push(format!("{}.1.pwconv1.weight", prefix));
            names.push(format!("{}.1.pwconv1.bias", prefix));
            names.push(format!("{}.1.pwconv2.weight", prefix));
            names.push(format!("{}.1.pwconv2.bias", prefix));
            names.push(format!("{}.1.gamma", prefix));
        }

        // Decoder: initial conv
        names.push("decoder.model.0.conv.weight".to_string());
        names.push("decoder.model.0.conv.bias".to_string());

        // Decoder blocks (4 blocks, each with snake + conv_transpose + 3 residual units)
        for i in 1..=4 {
            let prefix = format!("decoder.model.{}", i);
            names.push(format!("{}.block.0.alpha", prefix));
            names.push(format!("{}.block.1.conv.weight", prefix));
            names.push(format!("{}.block.1.conv.bias", prefix));
            for ru in 2..=4 {
                names.push(format!("{}.block.{}.block.0.alpha", prefix, ru));
                names.push(format!("{}.block.{}.block.1.conv.weight", prefix, ru));
                names.push(format!("{}.block.{}.block.1.conv.bias", prefix, ru));
                names.push(format!("{}.block.{}.block.2.alpha", prefix, ru));
                names.push(format!("{}.block.{}.block.3.conv.weight", prefix, ru));
                names.push(format!("{}.block.{}.block.3.conv.bias", prefix, ru));
            }
        }

        // Final snake + conv + tanh
        names.push("decoder.model.5.alpha".to_string());
        names.push("decoder.model.6.conv.weight".to_string());
        names.push("decoder.model.6.conv.bias".to_string());

        // Load all weights (populates the f16 cache via load_flat)
        let mut total_f16_bytes: usize = 0;
        let mut count = 0;
        for name in &names {
            if self.manifest.contains_key(name.as_str()) {
                let _ = self.load_flat(name);
                let cache = self.f16_cache.read().unwrap();
                if let Some((data, _)) = cache.get(name.as_str()) {
                    total_f16_bytes += data.len() * 2; // 2 bytes per f16
                }
                count += 1;
            }
        }

        let elapsed = warmup_start.elapsed();
        println!(
            "  DAC f16 weight cache: {} tensors, {:.1} MB f16 ({:.1} MB f32 equivalent), loaded in {:.0}ms",
            count,
            total_f16_bytes as f64 / 1e6,
            total_f16_bytes as f64 * 2.0 / 1e6,
            elapsed.as_secs_f64() * 1000.0,
        );

        (count, total_f16_bytes)
    }
}

/// Write WAV file (PCM 16-bit, mono, 44100 Hz)
/// Writes to a .tmp file first, then atomically renames to avoid serving partial files.
pub fn write_wav(path: &PathBuf, samples: &[f32], sample_rate: u32) {
    use std::io::Write;
    let num_samples = samples.len();
    let data_size = num_samples * 2;
    let file_size = 36 + data_size;

    let tmp_path = path.with_extension("wav.tmp");
    let mut f = fs::File::create(&tmp_path).expect("cannot create wav file");
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(file_size as u32).to_le_bytes()).unwrap();
    f.write_all(b"WAVE").unwrap();
    f.write_all(b"fmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
    f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
    f.write_all(&sample_rate.to_le_bytes()).unwrap();
    f.write_all(&(sample_rate * 2).to_le_bytes()).unwrap(); // byte rate
    f.write_all(&2u16.to_le_bytes()).unwrap(); // block align
    f.write_all(&16u16.to_le_bytes()).unwrap(); // bits per sample
    f.write_all(b"data").unwrap();
    f.write_all(&(data_size as u32).to_le_bytes()).unwrap();

    for &s in samples {
        let clamped = s.max(-1.0).min(1.0);
        let i16_val = (clamped * 32767.0) as i16;
        f.write_all(&i16_val.to_le_bytes()).unwrap();
    }
    drop(f);
    fs::rename(&tmp_path, path).expect("cannot rename tmp wav to final path");
}
