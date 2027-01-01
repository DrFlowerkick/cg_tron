use std::io;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;
macro_rules! parse_input {
    ($ x : expr , $ t : ident) => {
        $x.trim().parse::<$t>().unwrap()
    };
}
fn main() {
    let mut start = Instant::now();
    let time_out_first_turn = Duration::from_millis(80);
    let time_out_successive_turns = Duration::from_millis(60);
    let time_out_rec_input = Duration::from_millis(1);
    let time_out_no_rec_iterations = Duration::from_millis(10);
    let time_out_codingame_input = Duration::from_millis(60_000);
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        loop {
            let mut input_line = String::new();
            io::stdin().read_line(&mut input_line).unwrap();
            let inputs = input_line.split(" ").collect::<Vec<_>>();
            let n = parse_input!(inputs[0], usize);
            let p = parse_input!(inputs[1], usize);
            let mut tails: Four<Point> = Four::new();
            let mut heads: Four<Point> = Four::new();
            for _ in 0..n {
                let mut input_line = String::new();
                io::stdin().read_line(&mut input_line).unwrap();
                let inputs = input_line.split(" ").collect::<Vec<_>>();
                let x0 = 1 + parse_input!(inputs[0], i64);
                let y0 = 1 + parse_input!(inputs[1], i64);
                tails.push((x0, y0).into());
                let x1 = 1 + parse_input!(inputs[2], i64);
                let y1 = 1 + parse_input!(inputs[3], i64);
                heads.push((x1, y1).into());
            }
            if tx.send((n, p, tails, heads, Instant::now())).is_err() {
                break;
            }
        }
    });
    let expected_num_nodes = 400_000;
    type TronMCTS = PlainMCTS<
        TronGame,
        TronHeuristic,
        BaseConfig,
        DynamicC,
        HeuristicProgressiveWidening<TronGame, TronScore, TronHeuristic, BaseConfig>,
        SimFloodScore,
        TronScore,
        MostVisitedAndMaxMean,
        NoSolver,
    >;
    type TronTree = PlainTree<
        TronGame,
        TronHeuristic,
        TronMCTS,
        HybridWithScoreCache,
        PlainTTHashMap<TronState>,
    >;
    let mcts_tron = TronMCTS::new(BaseConfig::default(), BaseHeuristicConfig::default());
    let mut mcts_tron_tree = TronTree::new(expected_num_nodes);
    let mut game_data = TronState::default();
    let mut turn_counter = 0;
    let mut first_turn = true;
    let mut time_out = time_out_first_turn;
    let mut instant_input_received = Instant::now();
    let mut input_received = false;
    let mut duration_other_players = Duration::default();
    let mut number_of_iterations = 0;
    loop {
        match rx.recv_timeout(time_out_rec_input) {
            Ok((num_players, my_index, tails, heads, iir)) => {
                let time_elapsed = start.elapsed();
                if first_turn {
                    assert_eq!(
                        turn_counter, 0,
                        "Should have reset first_turn flag before receiving second input."
                    );
                    eprintln!("time of initial input: {:?}", time_elapsed);
                    game_data = TronState::new(num_players, my_index, tails, heads);
                    mcts_tron.set_root(&game_data, &mut mcts_tron_tree, 4);
                } else {
                    duration_other_players = time_elapsed;
                    turn_counter += 1;
                    game_data.update_state_from_input(my_index, heads);
                    if !mcts_tron.set_root(&game_data, &mut mcts_tron_tree, 4) {
                        eprintln!("Reset root after opponent move in turn {}.", turn_counter);
                    }
                }
                input_received = true;
                instant_input_received = iir;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if first_turn && !input_received {
                    continue;
                }
                let time_elapsed_since_start = start.elapsed();
                if time_elapsed_since_start > time_out_codingame_input {
                    panic!("Timeout while waiting for codingame input");
                }
                let (instant_iterations, time_out_iterations) = if input_received {
                    (instant_input_received, time_out)
                } else {
                    (Instant::now(), time_out_no_rec_iterations)
                };
                while instant_iterations.elapsed() < time_out_iterations {
                    mcts_tron.iterate(&mut mcts_tron_tree, turn_counter);
                    number_of_iterations += 1;
                }
                if input_received {
                    let (selected_move, _win_probability) =
                        mcts_tron.select_move(&mut mcts_tron_tree);
                    game_data = TronGame::apply_move(&game_data, selected_move);
                    println!(
                        "{}",
                        match selected_move {
                            Compass::N => "UP",
                            Compass::E => "RIGHT",
                            Compass::S => "DOWN",
                            Compass::W => "LEFT",
                            _ => panic!("unexpected move"),
                        }
                    );
                    let my_time = instant_input_received.elapsed();
                    assert!(mcts_tron.set_root(&game_data, &mut mcts_tron_tree, 1));
                    let prune_pred = |total_size: usize, size_from_root: usize| -> bool {
                        total_size / 10 < total_size - size_from_root
                    };
                    let prune_start = Instant::now();
                    mcts_tron_tree.prune_to_root_if(prune_pred);
                    let prune_time = prune_start.elapsed();
                    eprintln!(
                        "Iterations of turn {}: {}\n\
                        time of other players: {:?}\n\
                        time from my perspective: {:?}\n\
                        time for pruning: {:?}\n\
                        total time of iterations: {:?}",
                        turn_counter,
                        number_of_iterations,
                        duration_other_players,
                        my_time,
                        prune_time,
                        start.elapsed(),
                    );
                    number_of_iterations = 0;
                    time_out = time_out_successive_turns;
                    first_turn = false;
                    input_received = false;
                    start = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                panic!("Codingame input thread disconnected");
            }
        }
    }
}
#[derive(Clone)]
struct TronHeuristic {}
impl Heuristic<TronGame, TronScore> for TronHeuristic {
    type Config = BaseHeuristicConfig;
    fn evaluate_state(
        state: &<TronGame as MCTSGame>::State,
        _heuristic_config: &Self::Config,
    ) -> TronScore {
        state.flood_score
    }
    fn update_state(state: &mut <TronGame as MCTSGame>::State, _heuristic_config: &Self::Config) {
        state.update_flood_state();
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
struct TronOutcome {
    remaining_players: u32,
    ranking: Four<u32>,
}
impl TronOutcome {
    fn new(num_players: usize) -> Self {
        let mut new = Self {
            remaining_players: num_players as u32,
            ranking: Four::init(num_players as u32 - 1, num_players),
        };
        for i in 0..num_players {
            new.ranking[i] = 0;
        }
        new
    }
    fn set_rank(&mut self, index: usize) -> bool {
        self.remaining_players -= 1;
        self.ranking[index] = self.remaining_players;
        self.remaining_players == 1
    }
}
#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, Default)]
struct TronPlayer(usize);
impl TronPlayer {
    fn new(index: usize) -> Self {
        Self(index)
    }
    fn next_player(&self, player_list: Four<bool>) -> Self {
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
    fn previous_player(&self, player_list: Four<bool>) -> Self {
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
#[derive(Debug, Clone, Copy, Default)]
struct TronScore {
    score: Four<f32>,
}
impl TronScore {
    fn new(num_players: usize) -> Self {
        Self {
            score: Four::init(0.0, num_players),
        }
    }
}
impl From<TronOutcome> for TronScore {
    fn from(value: TronOutcome) -> Self {
        let mut score: Four<f32> = Four::init(0.0, value.ranking.len());
        let worst_rank = (value.ranking.len() - 1) as f32;
        for (i, rank) in value.ranking.iter().enumerate() {
            let s = (worst_rank - *rank as f32) / worst_rank;
            score[i] = s;
        }
        TronScore { score }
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
#[derive(Clone)]
struct SimFloodScore {}
impl SimulationPolicy<TronGame, TronScore, TronHeuristic, BaseConfig> for SimFloodScore {
    fn should_cutoff(
        _current_turn: usize,
        state: &TronState,
        _depth: usize,
        _mcts_config: &BaseConfig,
        _heuristic_config: &BaseHeuristicConfig,
    ) -> Option<TronScore> {
        Some(state.flood_score)
    }
}
use std::ops::BitOr;
use std::ops::BitOrAssign;
const ROWS: usize = 20;
const I_LAST_ROW: usize = ROWS + 1;
const EROWS: usize = ROWS + 2;
const ACTIVE_ROWS_MASK: u32 = 0b01_1111_1111_1111_1111_1110;
const ODD: u32 = 0b0010_1010_1010_1010_1010_1010_1010_1010;
const EVE: u32 = 0b0101_0101_0101_0101_0101_0101_0101_0100;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
struct BitMap {
    map: MyArray<u32, EROWS>,
}
impl BitMap {
    fn new() -> Self {
        Self {
            map: MyArray::init(0, EROWS),
        }
    }
    fn new_free() -> Self {
        let mut out = Self {
            map: MyArray::init(0b0111_1111_1111_1111_1111_1111_1111_1110, EROWS),
        };
        out.map[0] = 0;
        out.map[I_LAST_ROW] = 0;
        out
    }
    fn is_free(&self, pos: Point) -> bool {
        self.map[pos.y as usize] & 1 << pos.x != 0
    }
    fn set_bit(&mut self, pos: Point) {
        self.map[pos.y as usize] |= 1 << pos.x;
    }
    fn unset_bit(&mut self, pos: Point) {
        self.map[pos.y as usize] &= !(1 << pos.x);
    }
    fn is_all_zero(&self) -> bool {
        self.map.iter().all(|l| *l == 0)
    }
    fn approximate_moves(&self, head: Point) -> u32 {
        let mut white = 0;
        let mut black = 0;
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
type Four<T> = MyArray<T, 4>;
#[derive(Debug, Clone, Copy, Default)]
struct TronState {
    free: BitMap,
    tracks: Four<BitMap>,
    heads: Four<Point>,
    player_list: Four<bool>,
    current_player: TronPlayer,
    previous_player: TronPlayer,
    outcome: TronOutcome,
    flood_region: Four<BitMap>,
    flood_moves: Four<u32>,
    flood_score: TronScore,
}
impl PartialEq for TronState {
    fn eq(&self, other: &Self) -> bool {
        self.free == other.free
            && self.tracks == other.tracks
            && self.heads == other.heads
            && self.player_list == other.player_list
            && self.current_player == other.current_player
            && self.previous_player == other.previous_player
            && self.outcome == other.outcome
    }
}
impl Eq for TronState {}
impl Hash for TronState {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.free.hash(state);
        self.tracks.hash(state);
        self.heads.hash(state);
        self.player_list.hash(state);
        self.current_player.hash(state);
        self.previous_player.hash(state);
        self.outcome.hash(state);
    }
}
impl TronState {
    fn new(num_players: usize, my_index: usize, tails: Four<Point>, heads: Four<Point>) -> Self {
        let mut free = BitMap::new_free();
        let mut tracks = MyArray::init(BitMap::new(), num_players);
        for (index, (tail, head)) in tails.iter().zip(heads.iter()).enumerate() {
            free.unset_bit(*tail);
            free.unset_bit(*head);
            tracks[index].set_bit(*tail);
            tracks[index].set_bit(*head);
        }
        let player_list = Four::init(true, num_players);
        let current_player = TronPlayer::new(my_index);
        let previous_player = current_player.previous_player(player_list);
        let outcome = TronOutcome::new(num_players);
        let mut out = Self {
            free,
            tracks,
            heads,
            player_list,
            current_player,
            previous_player,
            outcome,
            flood_region: Four::init(BitMap::new(), num_players),
            flood_moves: Four::init(0, num_players),
            flood_score: TronScore::new(num_players),
        };
        out.update_flood_state();
        out
    }
    fn update_state_from_input(&mut self, my_index: usize, heads: Four<Point>) {
        self.current_player = TronPlayer::new(my_index);
        self.previous_player = self.current_player.previous_player(self.player_list);
        let mut player = self.current_player.next_player(self.player_list);
        loop {
            if heads[player.0].x == 0 {
                self.outcome.set_rank(player.0);
                self.set_player_dead(player);
            } else {
                self.heads[player.0] = heads[player.0];
                self.free.unset_bit(heads[player.0]);
                self.tracks[player.0].set_bit(heads[player.0]);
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
    fn flood_fill(
        &self,
        single_player: Option<TronPlayer>,
        conflict: Option<BitMap>,
    ) -> Option<Four<BitMap>> {
        let (player_list, mut player) = if let Some(sp) = single_player {
            assert!(self.player_list[sp.0]);
            let mut pl: Four<bool> = Four::init(false, self.player_list.len());
            pl[sp.0] = true;
            (pl, sp)
        } else {
            (self.player_list, self.current_player)
        };
        let conflict = if let Some(c) = conflict {
            c
        } else {
            BitMap::new()
        };
        let mut front: Four<BitMap> = Four::init(BitMap::new(), player_list.len());
        let mut active: Four<u32> = Four::init(0, player_list.len());
        for (index, head) in self
            .heads
            .iter()
            .zip(player_list.iter())
            .enumerate()
            .filter_map(|(i, (h, p))| p.then_some((i, *h)))
        {
            front[index].set_bit(head);
            active[index] = 1 << head.y;
        }
        let mut owned: Four<BitMap> = Four::init(BitMap::new(), player_list.len());
        let mut assigned = BitMap::new();
        while front.iter().any(|f| !f.is_all_zero()) {
            if front[player.0].is_all_zero() {
                player = player.next_player(player_list);
                continue;
            }
            let a = active[player.0];
            let row_mask = (a | a << 1 | a >> 1) & ACTIVE_ROWS_MASK;
            let mut new = [0; EROWS];
            let mut rm = row_mask;
            while rm != 0 {
                let row = rm.trailing_zeros() as usize;
                rm &= rm - 1;
                let neighbors = (front[player.0].map[row] << 1)
                    | (front[player.0].map[row] >> 1)
                    | front[player.0].map[row + 1]
                    | front[player.0].map[row - 1];
                new[row] = neighbors & self.free.map[row] & !assigned.map[row];
                if new[row] & conflict.map[row] > 1 {
                    return None;
                }
            }
            let mut new_active = 0;
            let mut rm = row_mask;
            while rm != 0 {
                let row = rm.trailing_zeros() as usize;
                rm &= rm - 1;
                front[player.0].map[row] = new[row];
                owned[player.0].map[row] |= new[row];
                assigned.map[row] |= new[row];
                if new[row] != 0 {
                    new_active |= 1 << row;
                }
            }
            active[player.0] = new_active;
            if single_player.is_none() {
                player = player.next_player(player_list);
            }
        }
        Some(owned)
    }
    fn update_flood_state(&mut self) {
        self.flood_region = self.flood_fill(None, None).unwrap();
        self.flood_moves = self
            .flood_region
            .iter()
            .zip(self.heads.iter())
            .map(|(r, h)| r.approximate_moves(*h))
            .collect();
        let k = 5.0;
        let living = self.player_list.iter().filter(|&&l| l).count() as f32;
        let mut eff: Four<f32> = Four::init(0.0, self.flood_moves.len());
        let mut pos = 0;
        for s in 0..self.flood_moves.len() {
            let p = (self.current_player.0 + s) % self.flood_moves.len();
            if self.player_list[p] {
                eff[p] = self.flood_moves[p] as f32 + 0.5 * pos as f32 / living;
                pos += 1;
            }
        }
        let duel = |moves_i: f32, moves_j: f32, k: f32| -> f32 {
            let r = moves_i / (moves_i + moves_j);
            1.0 / (1.0 + (-k * (r - 0.5)).exp())
        };
        for i in 0..self.flood_moves.len() {
            if !self.player_list[i] {
                continue;
            }
            let mut sum = 0.0;
            let mut count = 0;
            for j in 0..self.flood_moves.len() {
                if j != i && self.player_list[j] {
                    sum += duel(eff[i], eff[j], k);
                    count += 1;
                }
            }
            self.flood_score.score[i] = if count == 0 { 1.0 } else { sum / count as f32 };
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
struct TronGame {}
impl MCTSGame for TronGame {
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
            next_state.free.unset_bit(pos);
            next_state.tracks[state.current_player.0].set_bit(pos);
            next_state.heads[state.current_player.0] = pos;
        } else {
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
use std::iter::FromIterator;
use std::ops::Index;
use std::ops::IndexMut;
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
struct MyArray<T, const N: usize> {
    items: [T; N],
    n_items: usize,
}
impl<T: Copy + Clone + Default, const N: usize> MyArray<T, N> {
    fn new() -> Self {
        Self {
            items: [T::default(); N],
            n_items: 0,
        }
    }
    fn init(init_item: T, n_init_items: usize) -> Self {
        Self {
            items: [init_item; N],
            n_items: n_init_items,
        }
    }
    fn push(&mut self, item: T) {
        if self.n_items == N {
            panic!("line {}", line!());
        }
        self.items[self.n_items] = item;
        self.n_items += 1;
    }
    fn len(&self) -> usize {
        self.n_items
    }
    fn iter(&self) -> impl Iterator<Item = &T> {
        self.items.iter().take(self.n_items)
    }
}
impl<T: Copy + Clone + Default, const N: usize> Index<usize> for MyArray<T, N> {
    type Output = T;
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.n_items);
        &self.items[index]
    }
}
impl<T: Copy + Clone + Default, const N: usize> IndexMut<usize> for MyArray<T, N> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.n_items);
        &mut self.items[index]
    }
}
impl<T: Copy + Clone + Default, const N: usize> FromIterator<T> for MyArray<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut my_array: MyArray<T, N> = MyArray::new();
        for i in iter {
            my_array.push(i);
        }
        my_array
    }
}
impl<T: Copy + Clone + Default, const N: usize> Default for MyArray<T, N> {
    fn default() -> Self {
        Self::new()
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
enum Compass {
    N,
    NE,
    E,
    SE,
    S,
    SW,
    W,
    NW,
    #[default]
    Center,
}
impl From<Point> for Compass {
    fn from(value: Point) -> Self {
        match (value.x, value.y) {
            (0, 0) => Compass::Center,
            (0, -1) => Compass::N,
            (1, -1) => Compass::NE,
            (1, 0) => Compass::E,
            (1, 1) => Compass::SE,
            (0, 1) => Compass::S,
            (-1, 1) => Compass::SW,
            (-1, 0) => Compass::W,
            (-1, -1) => Compass::NW,
            _ => panic!("bad compass point"),
        }
    }
}
impl Compass {
    const fn cardinals() -> [Compass; 4] {
        [Compass::N, Compass::E, Compass::S, Compass::W]
    }
}
#[derive(Debug, Eq, PartialEq, Copy, Clone, Default, Hash, PartialOrd, Ord)]
struct Point {
    y: i64,
    x: i64,
}
impl From<(i64, i64)> for Point {
    fn from(value: (i64, i64)) -> Self {
        Point::new(value.0, value.1)
    }
}
impl From<Compass> for Point {
    fn from(value: Compass) -> Self {
        match value {
            Compass::Center => (0, 0).into(),
            Compass::N => (0, -1).into(),
            Compass::NE => (1, -1).into(),
            Compass::E => (1, 0).into(),
            Compass::SE => (1, 1).into(),
            Compass::S => (0, 1).into(),
            Compass::SW => (-1, 1).into(),
            Compass::W => (-1, 0).into(),
            Compass::NW => (-1, -1).into(),
        }
    }
}
impl Point {
    fn new(x: i64, y: i64) -> Self {
        Point { x, y }
    }
    fn add(&self, offset: impl Into<Point>) -> Point {
        let offset = offset.into();
        Point {
            x: self.x + offset.x,
            y: self.y + offset.y,
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
struct BaseConfig {
    exploration_constant: f32,
    exploration_boost: f32,
    progressive_widening_constant: f32,
    progressive_widening_exponent: f32,
    early_cut_off_turn: usize,
    early_cut_off_depth: usize,
}
impl Default for BaseConfig {
    fn default() -> Self {
        BaseConfig {
            exploration_constant: 1.40,
            exploration_boost: 1.0,
            progressive_widening_constant: 2.0,
            progressive_widening_exponent: 0.5,
            early_cut_off_turn: 1,
            early_cut_off_depth: 20,
        }
    }
}
impl MCTSConfig for BaseConfig {
    fn exploration_constant(&self) -> f32 {
        self.exploration_constant
    }
    fn progressive_widening_constant(&self) -> f32 {
        self.progressive_widening_constant
    }
    fn progressive_widening_exponent(&self) -> f32 {
        self.progressive_widening_exponent
    }
}
use rand::prelude::SliceRandom;
use rand::rng;
#[derive(Clone)]
struct HeuristicProgressiveWidening<G, S, H, Config>
where
    G: MCTSGame,
    S: SimulationScore<G>,
    H: Heuristic<G, S>,
    Config: MCTSConfig,
{
    unexpanded_objects: Option<Vec<(f32, MCTSObject<G>)>>,
    phantom: std::marker::PhantomData<(S, H, Config)>,
}
impl<G, S, H, Config> Default for HeuristicProgressiveWidening<G, S, H, Config>
where
    G: MCTSGame,
    S: SimulationScore<G>,
    H: Heuristic<G, S>,
    Config: MCTSConfig,
{
    fn default() -> Self {
        Self {
            unexpanded_objects: None,
            phantom: std::marker::PhantomData,
        }
    }
}
impl<G, S, H, Config> HeuristicProgressiveWidening<G, S, H, Config>
where
    G: MCTSGame,
    S: SimulationScore<G>,
    H: Heuristic<G, S>,
    Config: MCTSConfig,
{
    fn allowed_children(visits: usize, mcts_config: &Config) -> usize {
        if visits == 0 {
            1
        } else {
            (mcts_config.progressive_widening_constant()
                * (visits as f32).powf(mcts_config.progressive_widening_exponent()))
            .floor() as usize
        }
    }
    fn threshold(visits: usize, heuristic_config: &H::Config) -> f32 {
        heuristic_config.progressive_widening_initial_threshold()
            * heuristic_config
                .progressive_widening_decay_rate()
                .powi(visits as i32)
    }
}
impl<G, S, H, Config> ExpansionPolicy<G, S, H, Config>
    for HeuristicProgressiveWidening<G, S, H, Config>
where
    G: MCTSGame,
    S: SimulationScore<G>,
    H: Heuristic<G, S>,
    Config: MCTSConfig,
{
    fn should_expand(
        &self,
        visits: usize,
        num_children: usize,
        mcts_config: &Config,
        heuristic_config: &H::Config,
    ) -> bool {
        let threshold = Self::threshold(visits, heuristic_config);
        if let Some(states) = &self.unexpanded_objects
            && num_children < Self::allowed_children(visits, mcts_config)
            && states.iter().any(|(score, _)| *score >= threshold)
        {
            true
        } else {
            false
        }
    }
    fn pop_expandable_object(
        &mut self,
        current_turn: usize,
        state: &G::State,
        visits: usize,
        num_children: usize,
        force: bool,
        mcts_config: &Config,
        heuristic_config: &H::Config,
    ) -> MCTSObject<G> {
        if let Some(max_turn) = heuristic_config.max_turn()
            && current_turn > max_turn
        {
            if let Some(states) = &mut self.unexpanded_objects {
                if force || num_children < Self::allowed_children(visits, mcts_config) {
                    states.pop().map(|(_, o)| o).unwrap_or(MCTSObject::None)
                } else {
                    MCTSObject::None
                }
            } else {
                let mut objects = G::available_moves(state)
                    .map(|mv| (0.0, MCTSObject::Move(mv)))
                    .collect::<Vec<_>>();
                objects.shuffle(&mut rng());
                let mv = objects.pop().map(|(_, mv)| mv).unwrap_or(MCTSObject::None);
                self.unexpanded_objects = Some(objects);
                mv
            }
        } else if let Some(objects) = &mut self.unexpanded_objects {
            let threshold = Self::threshold(visits, heuristic_config);
            if force
                || (num_children < Self::allowed_children(visits, mcts_config)
                    && objects.iter().any(|(score, _)| *score >= threshold))
            {
                objects.pop().map(|(_, m)| m).unwrap_or(MCTSObject::None)
            } else {
                MCTSObject::None
            }
        } else {
            let mut heuristic_states = G::available_moves(state)
                .map(|mv| {
                    let mut new_state = G::apply_move(state, &mv);
                    H::update_state(&mut new_state, heuristic_config);
                    (
                        H::evaluate_state(state, heuristic_config)
                            .get_player_score(G::current_player(state)),
                        MCTSObject::State(mv, new_state),
                    )
                })
                .collect::<Vec<_>>();
            heuristic_states.shuffle(&mut rng());
            heuristic_states.sort_unstable_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            let state = heuristic_states
                .pop()
                .map(|(_, m)| m)
                .unwrap_or(MCTSObject::None);
            self.unexpanded_objects = Some(heuristic_states);
            state
        }
    }
    fn is_fully_expanded(&self) -> bool {
        if let Some(objects) = &self.unexpanded_objects {
            objects.is_empty()
        } else {
            false
        }
    }
}
#[derive(Clone)]
struct MostVisitedAndMaxMean;
impl<G> SelectMovePolicy<G> for MostVisitedAndMaxMean
where
    G: MCTSGame,
{
    fn select<'a, I>(c: I) -> Option<(&'a G::Move, f32)>
    where
        I: Iterator<Item = (&'a G::Move, MoveStats)>,
    {
        c.max_by(|(_, a), (_, b)| {
            a.visits_from_parent
                .cmp(&b.visits_from_parent)
                .then_with(|| {
                    (a.accumulated_value / a.acc_visits as f32)
                        .total_cmp(&(b.accumulated_value / b.acc_visits as f32))
                })
        })
        .map(|(m, ms)| (m, ms.get_win_probability()))
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct NoSolver {}
impl<G> SolverPolicy<G> for NoSolver
where
    G: MCTSGame,
{
    fn set_outcome(&mut self, _outcome: G::Outcome, _current_player: G::Player) {}
}
#[derive(Clone)]
struct DynamicC {}
impl<G, Config> UCTPolicy<G, Config> for DynamicC
where
    G: MCTSGame,
    Config: MCTSConfig,
{
    fn exploration_score(visits: usize, parent_visits: usize, mcts_config: &Config) -> f32 {
        if visits == 0 {
            return f32::INFINITY;
        }
        let dynamic_c = mcts_config.exploration_constant() / (1.0 + (visits as f32).sqrt());
        dynamic_c * ((parent_visits as f32).ln() / visits as f32).sqrt()
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
struct BaseHeuristicConfig {
    progressive_widening_initial_threshold: f32,
    progressive_widening_decay_rate: f32,
    early_cut_off_lower_bound: f32,
    early_cut_off_upper_bound: f32,
    max_turn: Option<usize>,
}
impl Default for BaseHeuristicConfig {
    fn default() -> Self {
        BaseHeuristicConfig {
            progressive_widening_initial_threshold: 0.8,
            progressive_widening_decay_rate: 0.95,
            early_cut_off_lower_bound: 0.05,
            early_cut_off_upper_bound: 0.95,
            max_turn: None,
        }
    }
}
impl HeuristicConfig for BaseHeuristicConfig {
    fn progressive_widening_initial_threshold(&self) -> f32 {
        self.progressive_widening_initial_threshold
    }
    fn progressive_widening_decay_rate(&self) -> f32 {
        self.progressive_widening_decay_rate
    }
    fn max_turn(&self) -> Option<usize> {
        self.max_turn
    }
}
use std::collections::HashMap;
use std::ops::SubAssign;
#[derive(Clone)]
struct TranspositionHashMap<State, ID>
where
    State: Eq + std::hash::Hash + Clone + Sync + Send,
    ID: Clone + Sync + Send,
{
    table: HashMap<State, ID>,
}
impl<State, ID> TranspositionTable<State, ID> for TranspositionHashMap<State, ID>
where
    State: Eq + std::hash::Hash + Clone + Sync + Send,
    ID: Copy + Clone + Sync + Send + PartialOrd + SubAssign,
{
    fn new(expected_num_nodes: usize) -> Self {
        Self {
            table: HashMap::with_capacity(expected_num_nodes),
        }
    }
    fn get(&self, state: &State) -> Option<&ID> {
        self.table.get(state)
    }
    fn insert(&mut self, state: State, value: ID) {
        assert!(self.table.insert(state, value).is_none());
    }
    fn update_ids(&mut self, min_id: ID) {
        self.table
            .extract_if(|_k, v| {
                if *v >= min_id {
                    *v -= min_id;
                    false
                } else {
                    true
                }
            })
            .count();
    }
    fn clear(&mut self) {
        self.table.clear();
    }
}
#[derive(Clone)]
struct BaseEdge<G, H, A, UC>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    UC: UCTCache<G, A::UCT, A::Config>,
{
    mv: G::Move,
    uct_cache: UC,
    phantom: std::marker::PhantomData<(H, A)>,
}
impl<G, H, A, UC> MCTSEdge<G, H, A> for BaseEdge<G, H, A, UC>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    UC: UCTCache<G, A::UCT, A::Config>,
{
    fn new(mv: G::Move) -> Self {
        Self {
            mv,
            uct_cache: UC::default(),
            phantom: std::marker::PhantomData,
        }
    }
    fn get_move(&self) -> &G::Move {
        &self.mv
    }
    fn calc_exploitation_score(&self) -> f32 {
        self.uct_cache.calc_exploitation_score()
    }
    fn calc_exploration_score(&mut self, parent_visits: usize, mcts_config: &A::Config) -> f32 {
        self.uct_cache
            .calc_exploration_score(parent_visits, mcts_config)
    }
    fn update_stats(&mut self, result: f32) {
        self.uct_cache.update_stats(result);
    }
    fn get_visits(&self) -> Option<usize> {
        self.uct_cache.get_visits()
    }
    fn get_accumulated_value(&self) -> Option<f32> {
        self.uct_cache.get_accumulated_value()
    }
}
#[derive(Clone)]
struct BaseNode<G, H, A, UC>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    UC: UCTCache<G, A::UCT, A::Config>,
{
    state: G::State,
    uct_cache: UC,
    expansion_policy: A::Expansion,
    solver: A::Solver,
}
impl<G, H, A, UC> MCTSNode<G, H, A> for BaseNode<G, H, A, UC>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    UC: UCTCache<G, A::UCT, A::Config>,
{
    fn new(state: G::State) -> Self {
        BaseNode {
            state,
            uct_cache: UC::default(),
            expansion_policy: A::Expansion::default(),
            solver: A::Solver::default(),
        }
    }
    fn get_state(&self) -> &G::State {
        &self.state
    }
    fn calc_exploitation_score(&self) -> f32 {
        self.uct_cache.calc_exploitation_score()
    }
    fn calc_exploration_score(&mut self, parent_visits: usize, mcts_config: &A::Config) -> f32 {
        self.uct_cache
            .calc_exploration_score(parent_visits, mcts_config)
    }
    fn update_stats(&mut self, result: f32) {
        self.uct_cache.update_stats(result);
    }
    fn get_visits(&self) -> Option<usize> {
        self.uct_cache.get_visits()
    }
    fn get_accumulated_value(&self) -> Option<f32> {
        self.uct_cache.get_accumulated_value()
    }
    fn should_expand(
        &self,
        visits: usize,
        num_children: usize,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> bool {
        self.expansion_policy
            .should_expand(visits, num_children, mcts_config, heuristic_config)
    }
    fn pop_expandable_object(
        &mut self,
        current_turn: usize,
        visits: usize,
        num_children: usize,
        force: bool,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> MCTSObject<G> {
        let (state, ep) = (&self.state, &mut self.expansion_policy);
        ep.pop_expandable_object(
            current_turn,
            state,
            visits,
            num_children,
            force,
            mcts_config,
            heuristic_config,
        )
    }
    fn is_fully_expanded(&self) -> bool {
        self.expansion_policy.is_fully_expanded()
    }
    fn set_outcome(&mut self, outcome: G::Outcome) {
        self.solver
            .set_outcome(outcome, G::current_player(&self.state));
    }
    fn get_outcome(&self) -> Option<G::Outcome> {
        self.solver.get_outcome(G::current_player(&self.state))
    }
    fn filter_selection(&self, child: &Self) -> bool {
        self.solver.filter_selection(&child.solver)
    }
    fn update_solver<'a>(&'a mut self, children: impl Iterator<Item = &'a Self>) -> bool {
        let is_fully_expanded = self.expansion_policy.is_fully_expanded();
        self.solver
            .update(children.map(|c| &c.solver), is_fully_expanded)
    }
    fn filter_select_move(&self, child: &Self) -> bool {
        self.solver.filter_select_move(&child.solver)
    }
}
#[derive(Clone)]
struct HybridWithScoreCache;
impl<G, H, A> UCTStatsPolicy<G, H, A> for HybridWithScoreCache
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
{
    type Node = ExploitationOnlyWithScoreCache;
    type Edge = ExplorationOnlyWithScoreCache;
}
#[derive(Clone, Default)]
struct ExploitationOnlyWithScoreCache {
    visits: usize,
    accumulated_value: f32,
    exploitation_score: f32,
}
impl<G, UCT, Config> UCTCache<G, UCT, Config> for ExploitationOnlyWithScoreCache
where
    G: MCTSGame,
    UCT: UCTPolicy<G, Config>,
    Config: MCTSConfig,
{
    fn calc_exploitation_score(&self) -> f32 {
        self.exploitation_score
    }
    fn update_stats(&mut self, result: f32) {
        self.visits += 1;
        self.accumulated_value += result;
        self.exploitation_score = UCT::exploitation_score(self.accumulated_value, self.visits);
    }
    fn get_visits(&self) -> Option<usize> {
        Some(self.visits)
    }
    fn get_accumulated_value(&self) -> Option<f32> {
        Some(self.accumulated_value)
    }
}
#[derive(Clone, Default)]
struct ExplorationOnlyWithScoreCache {
    visits: usize,
    exploration_score: f32,
    parent_visits: usize,
}
impl<G, UCT, Config> UCTCache<G, UCT, Config> for ExplorationOnlyWithScoreCache
where
    G: MCTSGame,
    UCT: UCTPolicy<G, Config>,
    Config: MCTSConfig,
{
    fn calc_exploration_score(&mut self, parent_visits: usize, mcts_config: &Config) -> f32 {
        if self.parent_visits != parent_visits {
            self.exploration_score =
                UCT::exploration_score(self.visits, parent_visits, mcts_config);
            self.parent_visits = parent_visits;
        }
        self.exploration_score
    }
    fn update_stats(&mut self, _result: f32) {
        self.visits += 1;
    }
    fn get_visits(&self) -> Option<usize> {
        Some(self.visits)
    }
}
#[derive(Clone, Copy)]
struct PlainMCTS<G, H, MC, UP, EP, SP, SS, MP, SO>
where
    G: MCTSGame,
    H: Heuristic<G, SS>,
    MC: MCTSConfig,
    UP: UCTPolicy<G, MC>,
    EP: ExpansionPolicy<G, SS, H, MC>,
    SP: SimulationPolicy<G, SS, H, MC>,
    SS: SimulationScore<G>,
    MP: SelectMovePolicy<G>,
    SO: SolverPolicy<G>,
{
    mcts_config: MC,
    heuristic_config: H::Config,
    phantom: std::marker::PhantomData<(UP, EP, SP, MP, SO)>,
}
impl<G, H, MC, UP, EP, SP, SS, MP, SO> PlainMCTS<G, H, MC, UP, EP, SP, SS, MP, SO>
where
    G: MCTSGame,
    H: Heuristic<G, SS>,
    MC: MCTSConfig,
    UP: UCTPolicy<G, MC>,
    EP: ExpansionPolicy<G, SS, H, MC>,
    SP: SimulationPolicy<G, SS, H, MC>,
    SS: SimulationScore<G>,
    MP: SelectMovePolicy<G>,
    SO: SolverPolicy<G>,
{
    fn new(mcts_config: MC, heuristic_config: H::Config) -> Self {
        Self {
            mcts_config,
            heuristic_config,
            phantom: std::marker::PhantomData,
        }
    }
}
impl<G, H, MC, UP, EP, SP, SS, MP, SO> MCTSAlgo<G, H>
    for PlainMCTS<G, H, MC, UP, EP, SP, SS, MP, SO>
where
    G: MCTSGame,
    H: Heuristic<G, SS>,
    MC: MCTSConfig,
    UP: UCTPolicy<G, MC>,
    EP: ExpansionPolicy<G, SS, H, MC>,
    SP: SimulationPolicy<G, SS, H, MC>,
    SS: SimulationScore<G>,
    MP: SelectMovePolicy<G>,
    SO: SolverPolicy<G>,
{
    type Config = MC;
    type UCT = UP;
    type Expansion = EP;
    type Simulation = SP;
    type MoveSelect = MP;
    type Solver = SO;
    type Score = SS;
    fn set_root(
        &self,
        state: &G::State,
        tree: &mut impl MCTSTree<G, H, Self>,
        max_depth: usize,
    ) -> bool {
        if let Some(root_id) = tree.root_id()
            && let Some(node_of_state_id) = tree.get_node_id(state, root_id, max_depth)
        {
            tree.set_root(node_of_state_id);
            return true;
        }
        tree.init_root(state.clone());
        false
    }
    fn iterate(
        &self,
        tree: &mut impl MCTSTree<G, H, Self>,
        current_turn: usize,
    ) -> Option<G::Outcome> {
        let mut current_path_node = tree.root_path_node();
        if let Some(outcome) = tree.get_target_outcome(current_path_node) {
            return Some(outcome);
        }
        let mut path = vec![current_path_node];
        'selection_and_expansion: loop {
            let mut force_expansion = false;
            while tree.count_children(tree.target(current_path_node)) > 0 {
                if tree.get_target_outcome(current_path_node).is_some() {
                    break 'selection_and_expansion;
                }
                if tree.should_target_expand(
                    current_path_node,
                    &self.mcts_config,
                    &self.heuristic_config,
                ) {
                    break;
                }
                match tree.select_child_with_best_uct(current_path_node, &self.mcts_config) {
                    Ok(best_path_node) => {
                        path.push(best_path_node);
                        current_path_node = best_path_node;
                    }
                    Err(true) => {
                        force_expansion = true;
                        break;
                    }
                    Err(false) => {
                        break 'selection_and_expansion;
                    }
                }
            }
            let current_id = tree.target(current_path_node);
            if (tree.get_target_visits(current_path_node) == 0 && path.len() > 1)
                || tree.get_target_outcome(current_path_node).is_some()
                || G::evaluate(tree.get_node_state(current_id)).is_some()
            {
                break 'selection_and_expansion;
            }
            let mut selected_path_node = None;
            loop {
                let (new_state, mv) = match tree.pop_target_expandable_object(
                    current_turn,
                    current_path_node,
                    force_expansion,
                    &self.mcts_config,
                    &self.heuristic_config,
                ) {
                    MCTSObject::Move(mv) => {
                        let mut ns = G::apply_move(tree.get_node_state(current_id), &mv);
                        H::update_state(&mut ns, &self.heuristic_config);
                        (ns, mv)
                    }
                    MCTSObject::State(mv, st) => (st, mv),
                    MCTSObject::None => break,
                };
                if let Some(cached_node_id) = tree.get_cached_node_id(&new_state) {
                    let linked_path_node = tree.link_child(current_id, mv, cached_node_id);
                    if tree.get_target_visits(linked_path_node) == 0 {
                        selected_path_node = Some(linked_path_node);
                    } else {
                        path.push(linked_path_node);
                        current_path_node = linked_path_node;
                        continue 'selection_and_expansion;
                    }
                } else {
                    let new_child_path_node = tree.add_child(current_id, mv, new_state);
                    selected_path_node = Some(new_child_path_node);
                }
            }
            let Some(selected_path_node) = selected_path_node else {
                panic!(
                    "if a node is not final, there should always be at least on expandable move."
                );
            };
            path.push(selected_path_node);
            current_path_node = selected_path_node;
            break;
        }
        let mut current_state = tree.get_node_state(tree.target(current_path_node)).clone();
        let simulation_result: SS =
            if let Some(outcome) = tree.get_target_outcome(current_path_node) {
                outcome.into()
            } else if let Some(outcome) = G::evaluate(&current_state) {
                tree.set_node_outcome(tree.target(current_path_node), outcome);
                outcome.into()
            } else {
                let mut depth = 0;
                loop {
                    if let Some(heuristic) = SP::should_cutoff(
                        current_turn,
                        &current_state,
                        depth,
                        &self.mcts_config,
                        &self.heuristic_config,
                    ) {
                        break heuristic;
                    }
                    current_state = match SP::select_object(
                        current_turn,
                        &current_state,
                        depth,
                        &self.mcts_config,
                        &self.heuristic_config,
                    ) {
                        MCTSObject::Move(mv) => G::apply_move(&current_state, &mv),
                        MCTSObject::State(_, st) => st,
                        MCTSObject::None => panic!("No available object"),
                    };
                    depth += 1;
                    if let Some(outcome) = G::evaluate(&current_state) {
                        break outcome.into();
                    }
                }
            };
        let mut previous_solver_changed = tree.get_target_outcome(*path.last().unwrap()).is_some();
        for path_node in path.into_iter().rev() {
            tree.update_stats(path_node, simulation_result);
            previous_solver_changed = tree.update_solver(path_node, previous_solver_changed)
        }
        None
    }
    fn select_move<'a>(&'a self, tree: &'a mut impl MCTSTree<G, H, Self>) -> (&'a G::Move, f32) {
        let root_id = tree
            .root_id()
            .expect("Root node must be initialized before selecting a move");
        tree.update_root_solver();
        let candidates = tree
            .get_children_path_nodes(root_id)
            .filter(|pn| tree.filter_select_move(*pn))
            .filter_map(|pn| {
                let visits_from_parent = tree.get_visits_from_parent(pn);
                (visits_from_parent > 0).then(|| {
                    (
                        tree.get_move(pn).expect("expected move"),
                        MoveStats {
                            visits_from_parent,
                            accumulated_value: tree.get_target_accumulated_value(pn),
                            acc_visits: tree.get_target_visits(pn),
                        },
                    )
                })
            });
        Self::MoveSelect::select(candidates).expect("expect move")
    }
}
type PlainTTHashMap<State> = TranspositionHashMap<State, usize>;
type Edges<G, H, A, UC> = Vec<Vec<(usize, BaseEdge<G, H, A, UC>)>>;
type ROChildrenIterItem<'a, G, H, A, UN, UE> = (
    PlainPathNode,
    &'a BaseNode<G, H, A, UN>,
    &'a BaseEdge<G, H, A, UE>,
);
type MutChildrenIterItem<'a, G, H, A, UN, UE> = (
    PlainPathNode,
    &'a mut BaseNode<G, H, A, UN>,
    &'a mut BaseEdge<G, H, A, UE>,
);
#[derive(Clone)]
struct PlainTree<G, H, A, USP, TT>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    USP: UCTStatsPolicy<G, H, A>,
    TT: TranspositionTable<G::State, usize>,
{
    nodes: Vec<BaseNode<G, H, A, USP::Node>>,
    edges: Edges<G, H, A, USP::Edge>,
    transposition_table: TT,
    root_id: usize,
}
impl<G, H, A, USP, TT> PlainTree<G, H, A, USP, TT>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    USP: UCTStatsPolicy<G, H, A>,
    TT: TranspositionTable<G::State, usize>,
{
    fn new(expected_num_nodes: usize) -> Self {
        PlainTree {
            nodes: Vec::with_capacity(expected_num_nodes),
            edges: Vec::with_capacity(expected_num_nodes),
            transposition_table: TranspositionTable::new(expected_num_nodes),
            root_id: 0,
        }
    }
    #[allow(clippy::type_complexity)]
    fn get_mut_parent_and_ro_children<'a>(
        &'a mut self,
        parent_id: usize,
    ) -> (
        &'a mut BaseNode<G, H, A, USP::Node>,
        impl Iterator<Item = ROChildrenIterItem<'a, G, H, A, USP::Node, USP::Edge>>,
    ) {
        let (nodes, edges) = (&mut self.nodes, &self.edges);
        let (before_parent, rest) = nodes.split_at_mut(parent_id);
        let (parent, after_parent) = rest.split_first_mut().expect("parent_id in range");
        let before_parent = &*before_parent;
        let after_parent = &*after_parent;
        let children_iter =
            edges[parent_id]
                .iter()
                .enumerate()
                .map(move |(edge_idx, (child_id, edge))| {
                    let node = if *child_id > parent_id {
                        &after_parent[child_id - parent_id - 1]
                    } else {
                        &before_parent[*child_id]
                    };
                    (
                        PlainPathNode::Via {
                            parent_id,
                            edge_idx,
                        },
                        node,
                        edge,
                    )
                });
        (parent, children_iter)
    }
    #[allow(clippy::type_complexity)]
    fn get_mut_parent_and_mut_children<'a>(
        &'a mut self,
        parent_id: usize,
    ) -> (
        &'a mut BaseNode<G, H, A, USP::Node>,
        impl Iterator<Item = MutChildrenIterItem<'a, G, H, A, USP::Node, USP::Edge>>,
    ) {
        let nodes_len = self.nodes.len();
        let nodes_ptr = self.nodes.as_mut_ptr();
        let edges = &mut self.edges[parent_id];
        debug_assert!(parent_id < nodes_len);
        debug_assert!(
            edges.iter().enumerate().all(|(i, (id, _))| {
                *id < nodes_len && *id != parent_id && edges[..i].iter().all(|(o, _)| o != id)
            }),
            "child ids must be in range, differ from the parent and be pairwise distinct"
        );
        let parent = unsafe { &mut *nodes_ptr.add(parent_id) };
        let children = edges
            .iter_mut()
            .enumerate()
            .map(move |(edge_idx, (child_id, edge))| {
                let child = unsafe { &mut *nodes_ptr.add(*child_id) };
                (
                    PlainPathNode::Via {
                        parent_id,
                        edge_idx,
                    },
                    child,
                    edge,
                )
            });
        (parent, children)
    }
    fn inner_update_solver(&mut self, id: usize) -> bool {
        let (parent, children_iter) = self.get_mut_parent_and_ro_children(id);
        parent.update_solver(children_iter.map(|(_, c, _)| c))
    }
    fn inner_link_child(
        &mut self,
        parent_id: usize,
        mv: G::Move,
        child_id: usize,
    ) -> PlainPathNode {
        let edge_idx = self.edges[parent_id].len();
        self.edges
            .get_mut(parent_id)
            .expect("Expected edges of parent.")
            .push((child_id, BaseEdge::new(mv)));
        PlainPathNode::Via {
            parent_id,
            edge_idx,
        }
    }
    fn get_parent_visits(&self, id: usize) -> usize {
        if let Some(visits) = self.nodes[id].get_visits() {
            visits
        } else {
            self.edges[id]
                .iter()
                .filter_map(|(_, e)| e.get_visits())
                .sum()
        }
    }
    fn get_parent_accumulated_value(&self, id: usize) -> f32 {
        if let Some(acc) = self.nodes[id].get_accumulated_value() {
            acc
        } else {
            self.edges[id]
                .iter()
                .filter_map(|(_, e)| e.get_accumulated_value())
                .sum()
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlainPathNode {
    Root(usize),
    Via { parent_id: usize, edge_idx: usize },
}
impl PlainPathNode {
    fn get_parent_id(&self) -> usize {
        match self {
            PlainPathNode::Root(root_id) => *root_id,
            PlainPathNode::Via { parent_id, .. } => *parent_id,
        }
    }
}
impl<G, H, A, USP, TT> MCTSTree<G, H, A> for PlainTree<G, H, A, USP, TT>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    USP: UCTStatsPolicy<G, H, A>,
    TT: TranspositionTable<G::State, usize>,
{
    type NodeID = usize;
    type PathNode = PlainPathNode;
    fn root_id(&self) -> Option<Self::NodeID> {
        if self.nodes.is_empty() {
            None
        } else {
            Some(self.root_id)
        }
    }
    fn init_root(&mut self, state: G::State) -> Self::NodeID {
        self.root_id = 0;
        self.transposition_table.clear();
        self.transposition_table.insert(state.clone(), self.root_id);
        self.nodes.clear();
        self.edges.clear();
        let root_node = BaseNode::new(state);
        self.nodes.push(root_node);
        self.edges.push(vec![]);
        self.root_id
    }
    fn set_root(&mut self, new_root_id: Self::NodeID) {
        self.root_id = new_root_id;
    }
    fn get_node_id(
        &self,
        state: &<G as MCTSGame>::State,
        start_node_id: Self::NodeID,
        max_depth: usize,
    ) -> Option<Self::NodeID> {
        if let Some(node_of_state_id) = self.get_cached_node_id(state) {
            return Some(node_of_state_id);
        }
        if self.nodes.len() <= start_node_id {
            return None;
        }
        let bfs = BfsWalker::new(self, None, max_depth);
        bfs.into_iter(self)
            .map(|pn| self.target(pn))
            .find(|id| self.get_node_state(*id) == state)
    }
    fn get_cached_node_id(&self, state: &G::State) -> Option<Self::NodeID> {
        self.transposition_table.get(state).copied()
    }
    fn get_node_state(&self, id: Self::NodeID) -> &G::State {
        self.nodes[id].get_state()
    }
    fn set_node_outcome(&mut self, id: Self::NodeID, outcome: G::Outcome) {
        self.nodes[id].set_outcome(outcome);
    }
    fn add_child(
        &mut self,
        parent_id: Self::NodeID,
        mv: G::Move,
        state: G::State,
    ) -> Self::PathNode {
        let child_id = self.nodes.len();
        self.transposition_table.insert(state.clone(), child_id);
        let child = BaseNode::new(state);
        self.nodes.push(child);
        self.edges.push(vec![]);
        self.inner_link_child(parent_id, mv, child_id)
    }
    fn link_child(
        &mut self,
        parent_id: Self::NodeID,
        mv: G::Move,
        child_id: Self::NodeID,
    ) -> Self::PathNode {
        assert_ne!(parent_id, child_id);
        assert!(child_id < self.nodes.len());
        assert!(self.edges[parent_id].iter().all(|e| e.0 != child_id));
        self.inner_link_child(parent_id, mv, child_id)
    }
    fn count_children(&self, id: Self::NodeID) -> usize {
        self.edges[id].len()
    }
    fn get_children_path_nodes<'a>(
        &'a self,
        parent_id: Self::NodeID,
    ) -> Box<dyn Iterator<Item = Self::PathNode> + 'a> {
        Box::new(
            self.edges[parent_id]
                .iter()
                .enumerate()
                .map(move |(edge_idx, _)| PlainPathNode::Via {
                    parent_id,
                    edge_idx,
                }),
        )
    }
    fn root_path_node(&self) -> Self::PathNode {
        PlainPathNode::Root(self.root_id)
    }
    fn target(&self, path_node: Self::PathNode) -> Self::NodeID {
        match path_node {
            PlainPathNode::Root(root_id) => root_id,
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => self.edges[parent_id][edge_idx].0,
        }
    }
    fn get_target_visits(&self, path_node: Self::PathNode) -> usize {
        match path_node {
            PlainPathNode::Root(root_id) => self.get_parent_visits(root_id),
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => {
                if let Some(visits) = self.nodes[self.target(path_node)].get_visits() {
                    visits
                } else {
                    self.edges[parent_id][edge_idx]
                        .1
                        .get_visits()
                        .expect("node or edge must contain visits.")
                }
            }
        }
    }
    fn get_target_accumulated_value(&self, path_node: Self::PathNode) -> f32 {
        match path_node {
            PlainPathNode::Root(root_id) => self.get_parent_accumulated_value(root_id),
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => {
                if let Some(acc) = self.nodes[self.target(path_node)].get_accumulated_value() {
                    acc
                } else {
                    self.edges[parent_id][edge_idx]
                        .1
                        .get_accumulated_value()
                        .expect("node or edge must contain accumulated value.")
                }
            }
        }
    }
    fn get_target_outcome(&self, path_node: Self::PathNode) -> Option<G::Outcome> {
        self.nodes[self.target(path_node)].get_outcome()
    }
    fn get_visits_from_parent(&self, path_node: Self::PathNode) -> usize {
        match path_node {
            PlainPathNode::Root(_) => 0,
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => {
                if let Some(visits) = self.edges[parent_id][edge_idx].1.get_visits() {
                    visits
                } else {
                    self.nodes[self.edges[parent_id][edge_idx].0]
                        .get_visits()
                        .expect("node or edge must contain visits.")
                }
            }
        }
    }
    fn select_child_with_best_uct(
        &mut self,
        path_node: Self::PathNode,
        mcts_config: &A::Config,
    ) -> Result<Self::PathNode, bool> {
        let parent_visits = self.get_parent_visits(self.target(path_node));
        let (parent, children_iter) = self.get_mut_parent_and_mut_children(self.target(path_node));
        let is_fully_expanded = parent.is_fully_expanded();
        let mut best_path_node: Option<_> = None;
        let mut best_uct = f32::NEG_INFINITY;
        for (pn, child, edge_to_child) in
            children_iter.filter(|(_, c, _)| parent.filter_selection(c))
        {
            let node_uct = child.calc_exploitation_score()
                + child.calc_exploration_score(parent_visits, mcts_config);
            let edge_uct = edge_to_child.calc_exploitation_score()
                + edge_to_child.calc_exploration_score(parent_visits, mcts_config);
            let uct = node_uct + edge_uct;
            if uct > best_uct {
                best_uct = uct;
                best_path_node = Some(pn);
            }
        }
        best_path_node.ok_or_else(|| {
            if is_fully_expanded {
                self.inner_update_solver(self.target(path_node));
                assert!(
                    self.get_target_outcome(path_node).is_some(),
                    "no path nodes for selection and update of parent solver did not solve it."
                );
                false
            } else {
                true
            }
        })
    }
    fn should_target_expand(
        &self,
        path_node: Self::PathNode,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> bool {
        let visits = self.get_target_visits(path_node);
        let id = self.target(path_node);
        let num_children = self.count_children(id);
        self.nodes[id].should_expand(visits, num_children, mcts_config, heuristic_config)
    }
    fn pop_target_expandable_object(
        &mut self,
        current_turn: usize,
        path_node: Self::PathNode,
        force: bool,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> MCTSObject<G> {
        let visits = self.get_target_visits(path_node);
        let id = self.target(path_node);
        let num_children = self.count_children(id);
        self.nodes[id].pop_expandable_object(
            current_turn,
            visits,
            num_children,
            force,
            mcts_config,
            heuristic_config,
        )
    }
    fn update_stats(&mut self, path_node: Self::PathNode, result: A::Score) {
        match path_node {
            PlainPathNode::Root(root_id) => {
                let acting_player = G::previous_player(self.get_node_state(root_id));
                self.nodes[root_id].update_stats(result.get_player_score(acting_player));
            }
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => {
                let child_id = self.edges[parent_id][edge_idx].0;
                let acting_player = G::previous_player(self.get_node_state(child_id));
                self.nodes[child_id].update_stats(result.get_player_score(acting_player));
                self.edges[parent_id][edge_idx]
                    .1
                    .update_stats(result.get_player_score(acting_player));
            }
        }
    }
    fn update_solver(&mut self, path_node: Self::PathNode, previous_solver_changed: bool) -> bool {
        let node_id = path_node.get_parent_id();
        if previous_solver_changed {
            self.inner_update_solver(node_id)
        } else {
            false
        }
    }
    fn update_root_solver(&mut self) -> bool {
        self.inner_update_solver(self.root_id)
    }
    fn filter_select_move(&self, path_node: Self::PathNode) -> bool {
        match path_node {
            PlainPathNode::Root(_) => true,
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => self.nodes[parent_id]
                .filter_select_move(&self.nodes[self.edges[parent_id][edge_idx].0]),
        }
    }
    fn get_move(&self, path_node: Self::PathNode) -> Option<&G::Move> {
        match path_node {
            PlainPathNode::Root(_) => None,
            PlainPathNode::Via {
                parent_id,
                edge_idx,
            } => Some(self.edges[parent_id][edge_idx].1.get_move()),
        }
    }
}
impl<G, H, A, USP, TT> PruneToRoot for PlainTree<G, H, A, USP, TT>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    USP: UCTStatsPolicy<G, H, A>,
    TT: TranspositionTable<G::State, usize>,
{
    fn prune_to_root(&mut self) {
        let Some(root_id) = self.root_id() else {
            return;
        };
        if root_id == 0 {
            return;
        }
        let min_id = self.edges[root_id..]
            .iter()
            .flat_map(|e| e.iter().map(|(i, _)| *i))
            .min()
            .unwrap_or_default();
        self.nodes.drain(..min_id);
        self.edges.drain(..min_id);
        for edge in self.edges.iter_mut() {
            for (child_id, _) in edge.iter_mut() {
                *child_id -= min_id;
            }
        }
        self.transposition_table.update_ids(min_id);
        self.set_root(0);
    }
    fn prune_to_root_if<F>(&mut self, pred: F)
    where
        F: Fn(usize, usize) -> bool,
    {
        let total_size = self.nodes.len();
        let size_from_root = total_size - self.root_id;
        if pred(total_size, size_from_root) {
            self.prune_to_root();
        }
    }
}
trait MCTSConfig: Clone + Sync + Send {
    fn exploration_constant(&self) -> f32 {
        1.4
    }
    fn progressive_widening_constant(&self) -> f32 {
        2.0
    }
    fn progressive_widening_exponent(&self) -> f32 {
        0.5
    }
}
trait SimulationScore<G: MCTSGame>:
    Sized + Clone + Copy + Default + Sync + Send + From<G::Outcome>
{
    fn get_player_score(&self, player: G::Player) -> f32;
}
trait MCTSAlgo<G: MCTSGame, H: Heuristic<G, Self::Score>>: Sized + Clone + Sync + Send {
    type Config: MCTSConfig;
    type UCT: UCTPolicy<G, Self::Config>;
    type Expansion: ExpansionPolicy<G, Self::Score, H, Self::Config>;
    type Simulation: SimulationPolicy<G, Self::Score, H, Self::Config>;
    type Score: SimulationScore<G>;
    type MoveSelect: SelectMovePolicy<G>;
    type Solver: SolverPolicy<G>;
    fn set_root(
        &self,
        state: &G::State,
        tree: &mut impl MCTSTree<G, H, Self>,
        max_depth: usize,
    ) -> bool;
    fn iterate(
        &self,
        tree: &mut impl MCTSTree<G, H, Self>,
        current_turn: usize,
    ) -> Option<G::Outcome>;
    fn select_move<'a>(&'a self, tree: &'a mut impl MCTSTree<G, H, Self>) -> (&'a G::Move, f32);
}
use rand::prelude::IteratorRandom;
trait UCTPolicy<G: MCTSGame, Config: MCTSConfig>: Clone + Sync + Send {
    fn exploitation_score(accumulated_value: f32, visits: usize) -> f32 {
        if visits == 0 {
            return 0.0;
        }
        accumulated_value / visits as f32
    }
    fn exploration_score(visits: usize, parent_visits: usize, mcts_config: &Config) -> f32 {
        if visits == 0 {
            return f32::INFINITY;
        }
        mcts_config.exploration_constant() * ((parent_visits as f32).ln() / visits as f32).sqrt()
    }
}
#[derive(Clone)]
enum MCTSObject<G: MCTSGame> {
    Move(G::Move),
    State(G::Move, G::State),
    None,
}
trait ExpansionPolicy<G: MCTSGame, S: SimulationScore<G>, H: Heuristic<G, S>, Config: MCTSConfig>:
    Clone + Sync + Send + Default
{
    fn should_expand(
        &self,
        _visits: usize,
        _num_children: usize,
        _mcts_config: &Config,
        _heuristic_config: &H::Config,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn pop_expandable_object(
        &mut self,
        current_turn: usize,
        state: &G::State,
        visits: usize,
        num_children: usize,
        force: bool,
        mcts_config: &Config,
        heuristic_config: &H::Config,
    ) -> MCTSObject<G>;
    fn is_fully_expanded(&self) -> bool;
}
trait SimulationPolicy<G: MCTSGame, S: SimulationScore<G>, H: Heuristic<G, S>, Config: MCTSConfig>:
    Clone + Sync + Send
{
    fn should_cutoff(
        _current_turn: usize,
        _state: &G::State,
        _depth: usize,
        _mcts_config: &Config,
        _heuristic_config: &H::Config,
    ) -> Option<S> {
        None
    }
    fn select_object(
        _current_turn: usize,
        state: &G::State,
        _depth: usize,
        _mcts_config: &Config,
        _heuristic_config: &H::Config,
    ) -> MCTSObject<G> {
        G::available_moves(state)
            .choose(&mut rng())
            .map(MCTSObject::Move)
            .unwrap_or(MCTSObject::None)
    }
}
#[derive(Clone, Copy)]
struct MoveStats {
    visits_from_parent: usize,
    accumulated_value: f32,
    acc_visits: usize,
}
impl MoveStats {
    fn get_win_probability(&self) -> f32 {
        self.accumulated_value / self.acc_visits as f32
    }
}
trait SelectMovePolicy<G: MCTSGame>: Clone + Sync + Send {
    fn select<'a, I>(candidates: I) -> Option<(&'a G::Move, f32)>
    where
        I: Iterator<Item = (&'a G::Move, MoveStats)>;
}
trait SolverPolicy<G: MCTSGame>: Clone + Sync + Send + Default {
    fn set_outcome(&mut self, outcome: G::Outcome, current_player: G::Player);
    fn get_outcome(&self, _current_player: G::Player) -> Option<G::Outcome> {
        None
    }
    fn filter_selection(&self, _child: &Self) -> bool {
        true
    }
    fn update<'a>(
        &'a mut self,
        _children: impl Iterator<Item = &'a Self>,
        _is_fully_expanded: bool,
    ) -> bool {
        false
    }
    fn filter_select_move(&self, _child: &Self) -> bool {
        true
    }
}
trait MCTSGame: Sized + Clone + Sync + Send {
    type State: Clone + PartialEq + Sync + Send;
    type Move: Clone + Sync + Send;
    type Player: GamePlayer;
    type Outcome: Clone + Copy + Sync + Send;
    fn available_moves<'a>(state: &'a Self::State) -> Box<dyn Iterator<Item = Self::Move> + 'a>;
    fn apply_move(state: &Self::State, mv: &Self::Move) -> Self::State;
    fn evaluate(state: &Self::State) -> Option<Self::Outcome>;
    fn current_player(state: &Self::State) -> Self::Player;
    fn previous_player(state: &Self::State) -> Self::Player;
}
use std::hash::Hash;
trait GamePlayer: PartialEq + Eq + Hash + Clone + Copy + Sync + Send {}
trait HeuristicConfig {
    fn progressive_widening_initial_threshold(&self) -> f32 {
        0.8
    }
    fn progressive_widening_decay_rate(&self) -> f32 {
        0.95
    }
    fn max_turn(&self) -> Option<usize> {
        None
    }
}
trait Heuristic<G: MCTSGame, S: SimulationScore<G>>: Clone + Sync + Send {
    type Config: HeuristicConfig + Clone + Sync + Send;
    fn evaluate_state(state: &G::State, heuristic_config: &Self::Config) -> S;
    fn update_state(state: &mut G::State, heuristic_config: &Self::Config);
}
trait TranspositionTable<State, ID>: Clone + Sync + Send {
    fn new(expected_num_nodes: usize) -> Self;
    fn get(&self, _state: &State) -> Option<&ID> {
        None
    }
    fn insert(&mut self, _state: State, _value: ID) {}
    fn update_ids(&mut self, _min_id: ID) {}
    fn clear(&mut self) {}
}
use std::fmt::Debug;
trait MCTSTree<G, H, A>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
{
    type NodeID: Clone + Copy + Eq + Debug;
    type PathNode: Clone + Copy + Eq + Debug;
    fn root_id(&self) -> Option<Self::NodeID>;
    fn init_root(&mut self, state: G::State) -> Self::NodeID;
    fn set_root(&mut self, new_root_id: Self::NodeID);
    fn get_node_id(
        &self,
        state: &G::State,
        start_node_id: Self::NodeID,
        max_depth: usize,
    ) -> Option<Self::NodeID>;
    fn get_cached_node_id(&self, state: &G::State) -> Option<Self::NodeID>;
    fn get_node_state(&self, id: Self::NodeID) -> &G::State;
    fn set_node_outcome(&mut self, id: Self::NodeID, outcome: G::Outcome);
    fn add_child(
        &mut self,
        parent_id: Self::NodeID,
        mv: G::Move,
        state: G::State,
    ) -> Self::PathNode;
    fn link_child(
        &mut self,
        parent_id: Self::NodeID,
        mv: G::Move,
        child_id: Self::NodeID,
    ) -> Self::PathNode;
    fn count_children(&self, id: Self::NodeID) -> usize;
    fn get_children_path_nodes<'a>(
        &'a self,
        parent_id: Self::NodeID,
    ) -> Box<dyn Iterator<Item = Self::PathNode> + 'a>;
    fn root_path_node(&self) -> Self::PathNode;
    fn target(&self, path_node: Self::PathNode) -> Self::NodeID;
    fn get_target_visits(&self, path_node: Self::PathNode) -> usize;
    fn get_target_accumulated_value(&self, path_node: Self::PathNode) -> f32;
    fn get_target_outcome(&self, path_node: Self::PathNode) -> Option<G::Outcome>;
    fn get_visits_from_parent(&self, path_node: Self::PathNode) -> usize;
    fn select_child_with_best_uct(
        &mut self,
        path_node: Self::PathNode,
        mcts_config: &A::Config,
    ) -> Result<Self::PathNode, bool>;
    fn should_target_expand(
        &self,
        path_node: Self::PathNode,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> bool;
    fn pop_target_expandable_object(
        &mut self,
        current_turn: usize,
        path_node: Self::PathNode,
        force: bool,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> MCTSObject<G>;
    fn update_stats(&mut self, path_node: Self::PathNode, result: A::Score);
    fn update_solver(&mut self, path_node: Self::PathNode, previous_solver_changed: bool) -> bool;
    fn update_root_solver(&mut self) -> bool;
    fn filter_select_move(&self, path_node: Self::PathNode) -> bool;
    fn get_move(&self, path_node: Self::PathNode) -> Option<&G::Move>;
}
trait MCTSEdge<G, H, A>: Clone + Sync + Send
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
{
    fn new(mv: G::Move) -> Self;
    fn get_move(&self) -> &G::Move;
    fn calc_exploitation_score(&self) -> f32;
    fn calc_exploration_score(&mut self, parent_visits: usize, mcts_config: &A::Config) -> f32;
    fn update_stats(&mut self, result: f32);
    fn get_visits(&self) -> Option<usize>;
    fn get_accumulated_value(&self) -> Option<f32>;
}
trait MCTSNode<G, H, A>: Clone + Sync + Send
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
{
    fn new(state: G::State) -> Self;
    fn get_state(&self) -> &G::State;
    fn calc_exploitation_score(&self) -> f32;
    fn calc_exploration_score(&mut self, parent_visits: usize, mcts_config: &A::Config) -> f32;
    fn update_stats(&mut self, result: f32);
    fn get_visits(&self) -> Option<usize>;
    fn get_accumulated_value(&self) -> Option<f32>;
    fn should_expand(
        &self,
        visits: usize,
        num_children: usize,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> bool;
    fn pop_expandable_object(
        &mut self,
        current_turn: usize,
        visits: usize,
        num_children: usize,
        force: bool,
        mcts_config: &A::Config,
        heuristic_config: &H::Config,
    ) -> MCTSObject<G>;
    fn is_fully_expanded(&self) -> bool;
    fn set_outcome(&mut self, outcome: G::Outcome);
    fn get_outcome(&self) -> Option<G::Outcome>;
    fn filter_selection(&self, child: &Self) -> bool;
    fn update_solver<'a>(&'a mut self, children: impl Iterator<Item = &'a Self>) -> bool;
    fn filter_select_move(&self, child: &Self) -> bool;
}
trait UCTCache<G, UCT, Config>: Clone + Sync + Send + Default
where
    G: MCTSGame,
    UCT: UCTPolicy<G, Config>,
    Config: MCTSConfig,
{
    fn update_stats(&mut self, _result: f32) {}
    fn calc_exploitation_score(&self) -> f32 {
        0.0
    }
    fn calc_exploration_score(&mut self, _parent_visits: usize, _mcts_config: &Config) -> f32 {
        0.0
    }
    fn get_visits(&self) -> Option<usize> {
        None
    }
    fn get_accumulated_value(&self) -> Option<f32> {
        None
    }
}
trait UCTStatsPolicy<G, H, A>: Clone
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
{
    type Node: UCTCache<G, A::UCT, A::Config>;
    type Edge: UCTCache<G, A::UCT, A::Config>;
}
trait PruneToRoot {
    fn prune_to_root(&mut self);
    fn prune_to_root_if<F>(&mut self, pred: F)
    where
        F: Fn(usize, usize) -> bool;
}
use std::collections::HashSet;
use std::collections::VecDeque;
struct BfsWalker<G, H, A, T>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    T: MCTSTree<G, H, A>,
    T::NodeID: std::hash::Hash,
{
    queue: VecDeque<(T::PathNode, usize)>,
    skip: HashSet<T::NodeID>,
    visited: HashSet<T::NodeID>,
    max_depth: usize,
    _phantom: std::marker::PhantomData<(G, H, A, T)>,
}
impl<G, H, A, T> BfsWalker<G, H, A, T>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    T: MCTSTree<G, H, A>,
    T::NodeID: std::hash::Hash,
{
    fn new(tree: &T, skip: impl IntoIterator<Item = T::NodeID>, max_depth: usize) -> Self {
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        let path_root = tree.root_path_node();
        queue.push_back((path_root, 0));
        visited.insert(tree.target(path_root));
        Self {
            queue,
            skip: skip.into_iter().collect(),
            visited,
            max_depth,
            _phantom: std::marker::PhantomData,
        }
    }
    fn next(&mut self, tree: &T) -> Option<T::PathNode> {
        let (path_node, depth) = self.queue.pop_front()?;
        if depth + 1 > self.max_depth {
            return Some(path_node);
        }
        for child_path_node in tree.get_children_path_nodes(tree.target(path_node)) {
            let child_id = tree.target(child_path_node);
            if !self.skip.contains(&child_id) && self.visited.insert(child_id) {
                self.queue.push_back((child_path_node, depth + 1));
            }
        }
        Some(path_node)
    }
    fn into_iter(self, tree: &T) -> BfsIterator<'_, G, H, A, T> {
        BfsIterator { walker: self, tree }
    }
}
struct BfsIterator<'a, G, H, A, T>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    T: MCTSTree<G, H, A>,
    T::NodeID: std::hash::Hash,
{
    walker: BfsWalker<G, H, A, T>,
    tree: &'a T,
}
impl<'a, G, H, A, T> Iterator for BfsIterator<'a, G, H, A, T>
where
    G: MCTSGame,
    H: Heuristic<G, A::Score>,
    A: MCTSAlgo<G, H>,
    T: MCTSTree<G, H, A>,
    T::NodeID: std::hash::Hash,
{
    type Item = T::PathNode;
    fn next(&mut self) -> Option<Self::Item> {
        self.walker.next(self.tree)
    }
}
