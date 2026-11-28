// game specific code

use my_lib::{
    my_compass::Compass,
    my_map_point::MapPoint,
    my_map_two_dim::MyMap2D,
    my_mcts::{GamePlayer, MCTSGame, SimulationScore},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronPlayerList {
    max_index: usize,
    ids: [Option<u8>; 4],
}

impl TronPlayerList {
    pub fn new(num_players: usize) -> Self {
        let mut new = Self {
            max_index: num_players - 1,
            ids: [None; 4],
        };
        for i in 0..num_players {
            let id: u8 = 1 << i;
            new.ids[i] = Some(id);
        }
        new
    }
    pub fn get_id(&self, player: TronPlayer) -> Option<u8> {
        self.ids[player.0]
    }
    pub fn set_dead(&mut self, player: TronPlayer) {
        self.ids[player.0] = None;
    }
    pub fn get_is_free_mask(&self) -> u8 {
        self.ids.into_iter().flatten().sum()
    }
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, Default)]
pub struct TronPlayer(usize);

impl TronPlayer {
    pub fn new(index: usize) -> Self {
        Self(index)
    }
    pub fn next_player(&self, player_list: &TronPlayerList) -> Self {
        let mut index = self.0;
        loop {
            index = if index == player_list.max_index {
                0
            } else {
                index + 1
            };
            if player_list.ids[index].is_some() {
                return Self(index);
            }
        }
    }
    pub fn previous_player(&self, player_list: &TronPlayerList) -> Self {
        let mut index = self.0;
        loop {
            index = if index == 0 {
                player_list.max_index
            } else {
                index - 1
            };
            if player_list.ids[index].is_some() {
                return Self(index);
            }
        }
    }
}

impl GamePlayer for TronPlayer {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronOutcome {
    num_players: u8,
    remaining_players: u8,
    ranking: [u8; 4],
}

impl TronOutcome {
    pub fn new(num_players: usize) -> Self {
        let mut new = Self {
            num_players: num_players as u8,
            remaining_players: num_players as u8,
            ranking: [num_players as u8 - 1; 4],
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
        let divisor = (value.num_players - 1) as f32;
        for (i, rank) in value.ranking.into_iter().enumerate() {
            let score = (value.num_players - 1 - rank) as f32 / divisor;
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

type TronMap = MyMap2D<u8, 30, 20>;
type TronPos = MapPoint<30, 20>;

#[derive(Debug, Clone, Copy, Default)]
pub struct InputPositions {
    tails: [Option<TronPos>; 4],
    heads: [Option<TronPos>; 4],
}

impl InputPositions {
    pub fn set_tail(&mut self, index: usize, x: i32, y: i32) {
        if x >= 0 {
            self.tails[index] = Some(TronPos::new(x as usize, y as usize));
        }
    }
    pub fn set_head(&mut self, index: usize, x: i32, y: i32) {
        if x >= 0 {
            self.heads[index] = Some(TronPos::new(x as usize, y as usize));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TronState {
    player_list: TronPlayerList,
    mask: u8,
    current_player: TronPlayer,
    previous_player: TronPlayer,
    outcome: TronOutcome,
    map: TronMap,
    heads: [TronPos; 4],
}

impl TronState {
    pub fn new(num_players: usize, my_index: usize, player_positions: InputPositions) -> Self {
        // init player list
        let player_list = TronPlayerList::new(num_players);
        let mask = player_list.get_is_free_mask();

        // init players
        let current_player = TronPlayer::new(my_index);
        let previous_player = current_player.previous_player(&player_list);

        // init outcome
        let outcome = TronOutcome::new(num_players);

        // init map and positions
        let mut map = TronMap::new();
        let mut heads = [TronPos::default(); 4];
        for (index, (tail, head)) in player_positions
            .tails
            .into_iter()
            .take(num_players)
            .flatten()
            .zip(player_positions.heads.into_iter().flatten())
            .enumerate()
        {
            let id = player_list.get_id(TronPlayer(index)).unwrap();
            map.set(tail, id);
            map.set(head, id);
            heads[index] = head;
        }

        Self {
            player_list,
            mask,
            current_player,
            previous_player,
            outcome,
            map,
            heads,
        }
    }
    pub fn update_state(&mut self, my_index: usize, player_positions: InputPositions) {
        // set players
        self.current_player = TronPlayer::new(my_index);
        self.previous_player = self.current_player.previous_player(&self.player_list);

        let mut player = self.current_player.next_player(&self.player_list);
        loop {
            if let Some(id) = self.player_list.get_id(player) {
                if let Some(head) = player_positions.heads[player.0] {
                    self.heads[player.0] = head;
                    self.map.set(head, id);
                } else {
                    // player is dead!
                    self.outcome.set_rank(player.0);
                    self.player_list.set_dead(player);
                }
            }
            if player == self.current_player {
                break;
            }
            player = player.next_player(&self.player_list);
        }
        self.mask = self.player_list.get_is_free_mask();
    }
    fn is_free(&self, pos: TronPos) -> bool {
        self.map.get(pos) & self.mask == 0
    }
    fn iter_neighbors(&self) -> impl Iterator<Item = Compass> {
        self.heads[self.current_player.0]
            .iter_neighbors(Compass::N, false, false, false)
            .filter(|(p, _)| self.map.get(*p) & self.mask == 0)
            .map(|(_, c)| c)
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
        if state.iter_neighbors().next().is_none() {
            return Box::new([Compass::N].into_iter());
        }
        Box::new(state.iter_neighbors())
    }

    fn apply_move(state: &Self::State, mv: &Self::Move) -> Self::State {
        let mut next_state = *state;
        next_state.previous_player = next_state.current_player;
        if let Some(next_pos) = next_state.heads[next_state.current_player.0].neighbor(*mv)
            && next_state.is_free(next_pos)
            && let Some(id) = next_state.player_list.get_id(next_state.current_player)
        {
            // free map tile -> move to it!
            next_state.map.set(next_pos, id);
            next_state.heads[next_state.current_player.0] = next_pos;
        } else {
            // collision or out of space!
            next_state.outcome.set_rank(next_state.current_player.0);
            next_state.player_list.set_dead(next_state.current_player);
            next_state.mask = next_state.player_list.get_is_free_mask();
        }
        next_state.current_player = next_state
            .current_player
            .next_player(&next_state.player_list);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tron_player_list() {
        let mut list = TronPlayerList::new(3);
        let mut player = TronPlayer::new(0);
        assert_eq!(list.get_id(player), Some(1));
        assert_eq!(list.ids[3], None);

        player = player.next_player(&list);
        assert_eq!(list.get_id(player), Some(2));

        player = player.next_player(&list);
        assert_eq!(list.get_id(player), Some(4));

        player = player.next_player(&list);
        assert_eq!(list.get_id(player), Some(1));

        assert_eq!(list.get_is_free_mask(), 7);

        list.set_dead(player);
        assert_eq!(list.ids[0], None);
        assert_eq!(list.get_is_free_mask(), 6);

        player = player.next_player(&list);
        assert_eq!(list.get_id(player), Some(2));

        player = player.next_player(&list);
        assert_eq!(list.get_id(player), Some(4));

        player = player.next_player(&list);
        assert_eq!(list.get_id(player), Some(2));
    }
}
