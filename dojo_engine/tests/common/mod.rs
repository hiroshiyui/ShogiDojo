//! Helpers for several test files.

use dojo_engine::nnue::features::FeatureSet;

/// A small random number generator, so that tests always do the same.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A number from `-limit` to `limit`.
    pub fn around_zero(&mut self, limit: i64) -> i64 {
        (self.next() >> 8) as i64 % (2 * limit + 1) - limit
    }
}

/// An `nn.bin` with random weights. The checksums are those of real files:
/// HalfKP from Suisho5, K-P as accepted by YaneuraOu's KP256 build.
pub fn random_file(set: FeatureSet) -> Vec<u8> {
    // The whole file's checksum is that of the first layer XOR that of the others.
    let first: u32 = match set {
        FeatureSet::HalfKp => 0x5D69_D7B8,
        FeatureSet::Kp => 0x3F57_15FF,
    };
    let layers = 0x3E5A_A6EE ^ 0x5D69_D7B8;
    let whole = first ^ layers;
    let mut random = Random(42);
    let mut file = Vec::new();
    for number in [0x7AF3_2F16, whole, 4] {
        file.extend(number.to_le_bytes());
    }
    file.extend(b"test");
    file.extend(first.to_le_bytes());
    for _ in 0..256 {
        file.extend((60 + random.around_zero(60) as i16).to_le_bytes());
    }
    for _ in 0..set.inputs() * 256 {
        file.extend((random.around_zero(20) as i16).to_le_bytes());
    }
    file.extend(layers.to_le_bytes());
    for (inputs, outputs, bias) in [(512, 32, 4000), (32, 32, 4000), (32, 1, 5000)] {
        for _ in 0..outputs {
            file.extend((random.around_zero(bias) as i32).to_le_bytes());
        }
        // Includes the extreme values, where 16-bit steps could overflow.
        for _ in 0..inputs * outputs {
            file.push(random.around_zero(127) as i8 as u8);
        }
    }
    file
}
