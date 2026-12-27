// utils for tron

use my_lib::{my_array::MyArray, my_geometry::my_point::Point};
use std::ops::{BitOr, BitOrAssign};

pub const COLUMNS: usize = 30;
pub const ROWS: usize = 20;
pub const ODD: u32 = 0b01010_10101_01010_10101_01010_10101;
pub const EVEN: u32 = 0b10101_01010_10101_01010_10101_01010;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BitMap {
    pub map: MyArray<u32, ROWS>,
}

impl BitMap {
    pub fn new() -> Self {
        Self {
            map: MyArray::init(0, ROWS),
        }
    }
    pub fn new_free() -> Self {
        Self {
            map: MyArray::init(0b11111_11111_11111_11111_11111_11111, ROWS),
        }
    }
    pub fn is_free(&self, pos: Point) -> bool {
        if !BitMap::is_valid_point(pos) {
            return false;
        }
        self.map[pos.y as usize] & 1 << pos.x != 0
    }
    pub fn set_bit(&mut self, pos: Point) {
        if BitMap::is_valid_point(pos) {
            self.map[pos.y as usize] |= 1 << pos.x;
        }
    }
    pub fn unset_bit(&mut self, pos: Point) {
        if BitMap::is_valid_point(pos) {
            self.map[pos.y as usize] &= !(1 << pos.x);
        }
    }
    pub fn is_all_zero(&self) -> bool {
        self.map.iter().all(|l| *l == 0)
    }
    pub fn count_ones(&self) -> u32 {
        self.map.iter().map(|l| l.count_ones()).sum()
    }
    pub fn is_valid_point(pos: Point) -> bool {
        pos.x >= 0 && pos.x < COLUMNS as i64 && pos.y >= 0 && pos.y < ROWS as i64
    }
    pub fn approximate_moves(&self, head: Point) -> u32 {
        let mut white = 0;
        let mut black = 0;
        // white -> true
        let mut head_color = false;
        for (y, row) in self.map.iter().enumerate() {
            let (white_mask, black_mask) = if y.is_multiple_of(2) {
                (ODD, EVEN)
            } else {
                (EVEN, ODD)
            };
            white += (row & white_mask).count_ones();
            black += (row & black_mask).count_ones();
            if (y as i64) == head.y {
                let x_bit = 1 << head.x;
                head_color = white_mask & x_bit > 1;
            }
        }
        if head_color {
            (2 * black).min(1 + 2 * white)
        } else {
            (2 * white).min(1 + 2 * black)
        }
    }
}

impl BitOr for BitMap {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        BitMap {
            map: self
                .map
                .iter()
                .zip(rhs.map.iter())
                .map(|(s, r)| s | r)
                .collect(),
        }
    }
}

impl BitOrAssign for BitMap {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}
