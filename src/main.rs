use my_lib::my_mcts::{
    BaseConfig, BaseHeuristicConfig, DynamicC, HeuristicProgressiveWidening, HybridWithScoreCache,
    MCTSAlgo, MCTSGame, MostVisitedAndMaxMean, NoSolver, PlainMCTS, PlainTTHashMap, PlainTree,
    PruneToRoot,
};
use my_lib::{my_compass::Compass, my_geometry::my_point::Point};

use std::io;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use cg_tron::{Four, SimFloodScore, TronGame, TronHeuristic, TronScore, TronState};

macro_rules! parse_input {
    ($x:expr, $t:ident) => {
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

    // start parallel thread for input of codingame
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        loop {
            let mut input_line = String::new();
            io::stdin().read_line(&mut input_line).unwrap();
            let inputs = input_line.split(" ").collect::<Vec<_>>();
            let n = parse_input!(inputs[0], usize); // total number of players (2 to 4).
            let p = parse_input!(inputs[1], usize); // your player number (0 to 3).
            let mut tails: Four<Point> = Four::new();
            let mut heads: Four<Point> = Four::new();
            for _ in 0..n {
                let mut input_line = String::new();
                io::stdin().read_line(&mut input_line).unwrap();
                let inputs = input_line.split(" ").collect::<Vec<_>>();
                // valid x and y starts at index 1, because of buffer row and columns
                let x0 = 1 + parse_input!(inputs[0], i64); // tail X coordinate of lightcycle (or -1)
                let y0 = 1 + parse_input!(inputs[1], i64); // tail Y coordinate of lightcycle (or -1)
                tails.push((x0, y0).into());
                let x1 = 1 + parse_input!(inputs[2], i64); // head X coordinate of lightcycle (or -1)
                let y1 = 1 + parse_input!(inputs[3], i64); // head Y coordinate of lightcycle (or -1)
                heads.push((x1, y1).into());
            }
            // send input
            if tx.send((n, p, tails, heads, Instant::now())).is_err() {
                break;
            }
        }
    });

    // prepare mcts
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

    // init variables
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
                // codingame input received: opponent move or initial input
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
                    // successive turn
                    //eprintln!("time elapsed other players: {:?}", time_elapsed);
                    duration_other_players = time_elapsed;
                    turn_counter += 1;
                    game_data.update_state_from_input(my_index, heads);
                    // set root to opponent move
                    if !mcts_tron.set_root(&game_data, &mut mcts_tron_tree, 4) {
                        eprintln!("Reset root after opponent move in turn {}.", turn_counter);
                    }
                }
                input_received = true;
                instant_input_received = iir;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if first_turn && !input_received {
                    // wait for first input!
                    continue;
                }
                // no new input received
                let time_elapsed_since_start = start.elapsed();
                if time_elapsed_since_start > time_out_codingame_input {
                    panic!("Timeout while waiting for codingame input");
                }
                // if no input has been received, expand mcts tree for some cycles
                // if input has been received, expand until time for turn has been running out
                let (instant_iterations, time_out_iterations) = if input_received {
                    (instant_input_received, time_out)
                } else {
                    (Instant::now(), time_out_no_rec_iterations)
                };
                while instant_iterations.elapsed() < time_out_iterations {
                    mcts_tron.iterate(&mut mcts_tron_tree, turn_counter);
                    number_of_iterations += 1;
                }
                // select move after given time_out
                if input_received {
                    // select my move and send it to codingame
                    let (selected_move, _win_probability) =
                        mcts_tron.select_move(&mut mcts_tron_tree);
                    game_data = TronGame::apply_move(&game_data, selected_move);
                    // send output to codingame engine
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
                    // set root to my move; we expect to always find root, since we selected move from existing nodes
                    assert!(mcts_tron.set_root(&game_data, &mut mcts_tron_tree, 1));
                    let prune_pred = |total_size: usize, size_from_root: usize| -> bool {
                        //total_size - size_from_root > size_from_root
                        total_size - size_from_root > total_size / 10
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
                    /*eprintln!(
                        "time from my perspective: {:?}\n\
                         total time of iterations: {:?}\n\
                         win probability: {}\n\
                         Iterations of turn {}: {}\n\
                         Size of tree: {}",
                        instant_input_received.elapsed(),
                        start.elapsed(),
                        win_probability,
                        turn_counter,
                        number_of_iterations,
                        mcts_tron_tree.get_tree_size()
                    );*/
                    // reset variables and timer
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
