//! Reading `nn.bin`, and the small layers behind the accumulator.
//!
//! All numbers are small integers. An activation (0.0 to 1.0) is stored as 0
//! to 127, and a weight of 1.0 as 64. So a layer's sum is 64 times too large,
//! and is divided by 64 (`>> 6`) before the next layer.

use super::features::FeatureSet;
use super::simd::Backend;
use std::fmt;

/// Outputs of the first layer for each view.
pub const WIDTH: usize = 256;
const HIDDEN: usize = 32;

/// Default of YaneuraOu, and right for the networks of ShogiDojo.
pub const FV_SCALE: i32 = 16;

const VERSION: u32 = 0x7AF3_2F16;

/// Why a file is not a usable network.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LoadError(String);

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot load the network: {}", self.0)
    }
}

impl std::error::Error for LoadError {}

/// A layer with 32 outputs whose weights are ordered for the `simd` module:
/// `[group of 4 inputs][output][input within the group]`.
struct Layer {
    bias: [i32; HIDDEN],
    weights: Vec<i8>,
}

pub struct Network {
    pub(super) set: FeatureSet,
    pub(super) backend: Backend,
    pub(super) first_bias: [i16; WIDTH],
    /// One row of `WIDTH` weights per input.
    first_weights: Vec<i16>,
    hidden1: Layer,
    hidden2: Layer,
    output_bias: i32,
    output_weights: [i8; HIDDEN],
    fv_scale: i32,
}

impl Network {
    /// Read the contents of an `nn.bin` with the shape K-P or HalfKP
    /// 256x2-32-32.
    pub fn from_bytes(data: &[u8]) -> Result<Network, LoadError> {
        let mut reader = Reader { data };
        if reader.u32()? != VERSION {
            return Err(LoadError("not an NNUE file".into()));
        }
        let shape = reader.u32()?;
        let length = reader.u32()? as usize;
        let description = String::from_utf8_lossy(reader.take(length)?).into_owned();
        let layers = layers_checksum();
        let set = [FeatureSet::Kp, FeatureSet::HalfKp]
            .into_iter()
            .find(|&set| first_checksum(set) ^ layers == shape)
            .ok_or_else(|| LoadError(format!("unsupported shape: {description}")))?;
        reader.expect(first_checksum(set))?;
        let first_bias = reader.i16s(WIDTH)?.try_into().expect("WIDTH numbers");
        let first_weights = reader.i16s(set.inputs() * WIDTH)?;
        reader.expect(layers)?;
        let hidden1 = reader.layer(2 * WIDTH)?;
        let hidden2 = reader.layer(HIDDEN)?;
        let output_bias = reader.i32s(1)?[0];
        let output_weights = reader.i8s(HIDDEN)?.try_into().expect("HIDDEN numbers");
        if !reader.data.is_empty() {
            return Err(LoadError("unexpected extra data at the end".into()));
        }
        Ok(Network {
            set,
            backend: Backend::best(),
            first_bias,
            first_weights,
            hidden1,
            hidden2,
            output_bias,
            output_weights,
            fv_scale: FV_SCALE,
        })
    }

    /// Final scores are divided by this. Suisho5's network needs 24.
    ///
    /// # Panics
    /// If `fv_scale` is not positive.
    pub fn set_fv_scale(&mut self, fv_scale: i32) {
        assert!(fv_scale > 0);
        self.fv_scale = fv_scale;
    }

    /// Use certain processor instructions instead of the best ones (for
    /// tests). Returns whether this processor has them.
    pub fn set_backend(&mut self, backend: Backend) -> bool {
        let available = backend.is_available();
        if available {
            self.backend = backend;
        }
        available
    }

    pub fn feature_set(&self) -> FeatureSet {
        self.set
    }

    #[inline]
    pub(super) fn first_row(&self, input: usize) -> &[i16; WIDTH] {
        self.first_weights[input * WIDTH..][..WIDTH].try_into().expect("a full row")
    }

    /// The layers after the first one. `mine` is the sum seen by the side to
    /// move. The result is that side's score.
    pub(super) fn propagate(&self, mine: &[i16; WIDTH], enemy: &[i16; WIDTH]) -> i32 {
        let mut x = [0; 2 * WIDTH];
        let (left, right) = x.split_at_mut(WIDTH);
        for (out, sum) in [(left, mine), (right, enemy)] {
            for (o, &s) in out.iter_mut().zip(sum) {
                *o = s.clamp(0, 127) as i8;
            }
        }
        let x = self.hidden(&self.hidden1, &x);
        let x = self.hidden(&self.hidden2, &x);
        let mut sum = self.output_bias;
        for (&input, &weight) in x.iter().zip(&self.output_weights) {
            sum += input as i32 * weight as i32;
        }
        sum / self.fv_scale
    }

    #[inline]
    fn hidden(&self, layer: &Layer, input: &[i8]) -> [i8; HIDDEN] {
        let mut sums = layer.bias;
        self.backend.add_products(&mut sums, input, &layer.weights);
        sums.map(|sum| (sum >> 6).clamp(0, 127) as i8)
    }
}

/// Checksums that identify the network's shape; the rules are YaneuraOu's.
fn first_checksum(set: FeatureSet) -> u32 {
    let features = match set {
        FeatureSet::HalfKp => 0x5D69_D5B9 ^ 1,
        FeatureSet::Kp => 0xD3CE_E169 ^ 0x764C_FB4B_u32.rotate_left(1),
    };
    features ^ (2 * WIDTH) as u32
}

fn layers_checksum() -> u32 {
    let affine = |before: u32, outputs: usize| {
        (0xCC03_DAE4_u32.wrapping_add(outputs as u32)) ^ before.rotate_right(1)
    };
    let mut value = 0xEC42_E90D ^ (2 * WIDTH) as u32;
    for _ in 0..2 {
        value = affine(value, HIDDEN).wrapping_add(0x538D_24C7);
    }
    affine(value, 1)
}

struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], LoadError> {
        let (head, rest) =
            self.data.split_at_checked(count).ok_or_else(|| LoadError("file too short".into()))?;
        self.data = rest;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, LoadError> {
        Ok(self.i32s(1)?[0] as u32)
    }

    fn expect(&mut self, checksum: u32) -> Result<(), LoadError> {
        if self.u32()? == checksum { Ok(()) } else { Err(LoadError("damaged file".into())) }
    }

    fn i32s(&mut self, count: usize) -> Result<Vec<i32>, LoadError> {
        let (numbers, _) = self.take(count * 4)?.as_chunks();
        Ok(numbers.iter().map(|&b| i32::from_le_bytes(b)).collect())
    }

    fn i16s(&mut self, count: usize) -> Result<Vec<i16>, LoadError> {
        let (numbers, _) = self.take(count * 2)?.as_chunks();
        Ok(numbers.iter().map(|&b| i16::from_le_bytes(b)).collect())
    }

    fn i8s(&mut self, count: usize) -> Result<Vec<i8>, LoadError> {
        Ok(self.take(count)?.iter().map(|&b| b as i8).collect())
    }

    /// The file has one row of weights per output; see [`Layer`] for our order.
    fn layer(&mut self, inputs: usize) -> Result<Layer, LoadError> {
        let bias = self.i32s(HIDDEN)?.try_into().expect("HIDDEN numbers");
        let rows = self.i8s(inputs * HIDDEN)?;
        let mut weights = Vec::with_capacity(rows.len());
        for group in 0..inputs / 4 {
            for output in 0..HIDDEN {
                weights.extend_from_slice(&rows[output * inputs + group * 4..][..4]);
            }
        }
        Ok(Layer { bias, weights })
    }
}
