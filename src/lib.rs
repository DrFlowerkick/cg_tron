// game specific code

use my_lib::{
    my_array::MyArray,
    my_compass::Compass,
    my_geometry::my_point::Point,
    my_mcts::{GamePlayer, MCTSGame, SimulationScore},
};
use std::ops::{BitOr, BitOrAssign};

pub type Four<T> = MyArray<T, 4>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
struct BitMap {
    map: MyArray<u32, 20>,
}

impl BitMap {
    fn new() -> Self {
        Self {
            map: MyArray::init(0, 20),
        }
    }
    fn new_free() -> Self {
        Self {
            map: MyArray::init(0b11111_11111_11111_11111_11111_11111, 20),
        }
    }
    fn is_free(&self, pos: Point) -> bool {
        if !BitMap::is_valid_point(pos) {
            return false;
        }
        self.map[pos.y as usize] & 1 << pos.x != 0
    }
    fn set_bit(&mut self, pos: Point) {
        if BitMap::is_valid_point(pos) {
            self.map[pos.y as usize] |= 1 << pos.x;
        }
    }
    fn unset_bit(&mut self, pos: Point) {
        if BitMap::is_valid_point(pos) {
            self.map[pos.y as usize] &= !(1 << pos.x);
        }
    }

    fn is_valid_point(pos: Point) -> bool {
        pos.x >= 0 && pos.x < 30 && pos.y >= 0 && pos.y < 20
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

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, Default)]
pub struct TronPlayer(usize);

impl TronPlayer {
    pub fn new(index: usize) -> Self {
        Self(index)
    }
    pub fn next_player(&self, player_list: Four<bool>) -> Self {
        let mut index = self.0;
        loop {
            index = if index == player_list.len() - 1 {
                0
            } else {
                index + 1
            };
            if player_list[index] {
                return Self(index);
            }
        }
    }
    pub fn previous_player(&self, player_list: Four<bool>) -> Self {
        let mut index = self.0;
        loop {
            index = if index == 0 {
                player_list.len() - 1
            } else {
                index - 1
            };
            if player_list[index] {
                return Self(index);
            }
        }
    }
}

impl GamePlayer for TronPlayer {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronOutcome {
    remaining_players: u32,
    ranking: Four<u32>,
}

impl TronOutcome {
    pub fn new(num_players: usize) -> Self {
        let mut new = Self {
            remaining_players: num_players as u32,
            ranking: Four::init(num_players as u32 - 1, num_players),
        };
        for i in 0..num_players {
            new.ranking[i] = 0;
        }
        new
    }
    pub fn set_rank(&mut self, index: usize) -> bool {
        // set rank of player before you set player dead!
        self.remaining_players -= 1;
        self.ranking[index] = self.remaining_players;
        // final ranking?
        self.remaining_players == 1
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TronScore {
    score: [f32; 4],
}

impl From<TronOutcome> for TronScore {
    fn from(value: TronOutcome) -> Self {
        let mut ts = Self::default();
        let worst_rank = (value.ranking.len() - 1) as f32;
        for (i, rank) in value.ranking.iter().enumerate() {
            let score = (worst_rank - *rank as f32) / worst_rank;
            ts.score[i] = score;
        }
        ts
    }
}

impl<G> SimulationScore<G> for TronScore
where
    G: MCTSGame<Player = TronPlayer, Outcome = TronOutcome>,
{
    fn get_player_score(&self, player: G::Player) -> f32 {
        self.score[player.0]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronState {
    free: BitMap,
    tracks: Four<BitMap>,
    heads: Four<Point>,
    player_list: Four<bool>,
    current_player: TronPlayer,
    previous_player: TronPlayer,
    outcome: TronOutcome,
}

impl TronState {
    pub fn new(
        num_players: usize,
        my_index: usize,
        tails: Four<Point>,
        heads: Four<Point>,
    ) -> Self {
        // init bitmaps
        let mut free = BitMap::new_free();
        let mut tracks = MyArray::init(BitMap::new(), num_players);

        for (index, (tail, head)) in tails.iter().zip(heads.iter()).enumerate() {
            free.unset_bit(*tail);
            free.unset_bit(*head);
            tracks[index].set_bit(*tail);
            tracks[index].set_bit(*head);
        }

        // init player list
        let player_list = Four::init(true, num_players);

        // init players
        let current_player = TronPlayer::new(my_index);
        let previous_player = current_player.previous_player(player_list);

        // init outcome
        let outcome = TronOutcome::new(num_players);

        Self {
            free,
            tracks,
            heads,
            player_list,
            current_player,
            previous_player,
            outcome,
        }
    }
    pub fn update_state(&mut self, my_index: usize, heads: Four<Point>) {
        // set players
        self.current_player = TronPlayer::new(my_index);
        self.previous_player = self.current_player.previous_player(self.player_list);

        let mut player = self.current_player.next_player(self.player_list);
        loop {
            if BitMap::is_valid_point(heads[player.0]) {
                self.heads[player.0] = heads[player.0];
                self.free.unset_bit(heads[player.0]);
                self.tracks[player.0].set_bit(heads[player.0]);
            } else {
                self.outcome.set_rank(player.0);
                self.set_player_dead(player);
            }

            if player == self.current_player {
                break;
            }
            player = player.next_player(self.player_list);
        }
    }
    fn set_player_dead(&mut self, player: TronPlayer) {
        self.free |= self.tracks[player.0];
        self.tracks[player.0] = BitMap::new();
        self.player_list[player.0] = false;
    }
    fn iter_neighbors(&self, pos: Point) -> impl Iterator<Item = (Compass, Point)> {
        Compass::cardinals().into_iter().filter_map(move |c| {
            let n = pos.add(c);
            self.free.is_free(n).then_some((c, n))
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TronMCTSGame {}

impl MCTSGame for TronMCTSGame {
    type State = TronState;
    type Move = Compass;
    type Player = TronPlayer;
    type Outcome = TronOutcome;

    fn available_moves<'a>(state: &'a Self::State) -> Box<dyn Iterator<Item = Self::Move> + 'a> {
        let pos = state.heads[state.current_player.0];
        if state.iter_neighbors(pos).next().is_none() {
            return Box::new([Compass::N].into_iter());
        }
        Box::new(state.iter_neighbors(pos).map(|(c, _)| c))
    }

    fn apply_move(state: &Self::State, mv: &Self::Move) -> Self::State {
        let mut next_state = *state;
        next_state.previous_player = next_state.current_player;
        let pos = state.heads[state.current_player.0].add(*mv);
        if state.free.is_free(pos) {
            // free map tile -> move to it!
            next_state.free.unset_bit(pos);
            next_state.tracks[state.current_player.0].set_bit(pos);
            next_state.heads[state.current_player.0] = pos;
        } else {
            // collision or out of space!
            next_state.outcome.set_rank(next_state.current_player.0);
            next_state.player_list[state.current_player.0] = false;
            next_state.set_player_dead(state.current_player);
        }
        next_state.current_player = next_state
            .current_player
            .next_player(next_state.player_list);
        next_state
    }

    fn evaluate(state: &Self::State) -> Option<Self::Outcome> {
        (state.outcome.remaining_players == 1).then_some(state.outcome)
    }

    fn current_player(state: &Self::State) -> Self::Player {
        state.current_player
    }

    fn previous_player(state: &Self::State) -> Self::Player {
        state.previous_player
    }
}
