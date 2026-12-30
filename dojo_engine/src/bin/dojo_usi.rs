//! The engine as a program for Shogi apps such as ShogiHome (将棋ホーム).
//!
//! Set the option `EvalFile` to a network trained by ShogiDojo.

fn main() {
    dojo_engine::usi::Engine::new(std::io::stdout()).run(std::io::stdin().lock());
}
