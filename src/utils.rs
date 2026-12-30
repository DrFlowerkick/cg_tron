// utils for tron

use my_lib::{my_array::MyArray, my_geometry::my_point::Point};
use std::ops::{BitOr, BitOrAssign};

pub const ROWS: usize = 20;
pub const I_LAST_ROW: usize = ROWS + 1;
pub const EROWS: usize = ROWS + 2;
pub const ACTIVE_ROWS_MASK: u32 = 0b01_1111_1111_1111_1111_1110;
pub const ODD: u32 = 0b0010_1010_1010_1010_1010_1010_1010_1010;
pub const EVE: u32 = 0b0101_0101_0101_0101_0101_0101_0101_0100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BitMap {
    pub map: MyArray<u32, EROWS>,
}

impl BitMap {
    pub fn new() -> Self {
        Self {
            // valid rows start at index 1 and end at index =ROWS
            map: MyArray::init(0, EROWS),
        }
    }
    pub fn new_free() -> Self {
        // valid rows start at index 1 and end at index =ROWS
        let mut out = Self {
            map: MyArray::init(0b0111_1111_1111_1111_1111_1111_1111_1110, EROWS),
        };
        out.map[0] = 0;
        out.map[I_LAST_ROW] = 0;
        out
    }
    pub fn is_free(&self, pos: Point) -> bool {
        self.map[pos.y as usize] & 1 << pos.x != 0
    }
    pub fn set_bit(&mut self, pos: Point) {
        self.map[pos.y as usize] |= 1 << pos.x;
    }
    pub fn unset_bit(&mut self, pos: Point) {
        self.map[pos.y as usize] &= !(1 << pos.x);
    }
    pub fn is_all_zero(&self) -> bool {
        self.map.iter().all(|l| *l == 0)
    }
    pub fn count_ones(&self) -> u32 {
        self.map.iter().map(|l| l.count_ones()).sum()
    }
    pub fn approximate_moves(&self, head: Point) -> u32 {
        let mut white = 0;
        let mut black = 0;
        // white -> true
        let mut head_color = false;
        for (y, row) in self.map.iter().enumerate().skip(1).take(ROWS) {
            let (white_mask, black_mask) = if y.is_multiple_of(2) {
                (ODD, EVE)
            } else {
                (EVE, ODD)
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
