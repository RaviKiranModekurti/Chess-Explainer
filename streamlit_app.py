import base64
import io
import os
import re
import shutil
import requests
import chess
import chess.pgn
import chess.svg
import chess.engine
import streamlit as st
from google import genai

# --- Configuration ---
MODEL_NAME = "gemini-3.5-flash-lite"  # Free-tier eligible & fast
EVAL_SWING_THRESHOLD = 0.70

# Find Stockfish automatically (works on Linux/Streamlit Cloud & local PATH)
STOCKFISH_PATH = shutil.which("stockfish") or "/usr/games/stockfish"


def get_api_key(user_key: str) -> str:
    if user_key.strip():
        return user_key.strip()
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    return os.environ.get("GEMINI_API_KEY", "")


def render_board(board: chess.Board, last_move: chess.Move | None = None, flip: bool = False, size: int = 420):
    """Renders a crisp SVG chessboard directly inside Streamlit."""
    check_sq = board.king(board.turn) if board.is_check() else None
    orientation = chess.BLACK if flip else chess.WHITE
    svg = chess.svg.board(
        board=board,
        orientation=orientation,
        lastmove=last_move,
        check=check_sq,
        size=size,
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    st.markdown(
        f'<div style="display:flex; justify-content:center;"><img src="data:image/svg+xml;base64,{b64}" width="{size}"/></div>',
        unsafe_allow_html=True,
    )


def format_score(score: chess.engine.PovScore, turn: chess.Color) -> tuple[str, float]:
    s = score.pov(turn)
    if s.is_mate():
        m = s.mate()
        return f"Mate in {m}", (100.0 if m > 0 else -100.0)
    cp = s.score()
    if cp is None:
        return "0.00", 0.0
    return f"{cp / 100:+.2f}", cp / 100.0


def pv_to_san(board: chess.Board, pv_moves: list[chess.Move], max_plies: int = 6) -> str:
    temp = board.copy()
    san_list = []
    for move in pv_moves[:max_plies]:
        if move not in temp.legal_moves:
            break
        san_list.append(temp.san(move))
        temp.push(move)
    return " ".join(san_list)


def analyze_and_explain(
    board_before: chess.Board,
    played_move: chess.Move,
    api_key: str,
    think_time: float = 0.4,
    force_llm: bool = False,
):
    turn_color = "White" if board_before.turn == chess.WHITE else "Black"
    played_san = board_before.san(played_move)

    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        best_info = engine.analyse(board_before, chess.engine.Limit(time=think_time))
        best_move = best_info["pv"][0]
        best_san = board_before.san(best_move)
        best_eval_str, best_eval_num = format_score(best_info["score"], board_before.turn)
        best_line = pv_to_san(board_before, best_info["pv"])

        board_after = board_before.copy()
        board_after.push(played_move)
        after_info = engine.analyse(board_after, chess.engine.Limit(time=think_time))
        played_eval_str, played_eval_num = format_score(after_info["score"], board_before.turn)
        refutation_line = pv_to_san(board_after, after_info.get("pv", []))

    swing = abs(best_eval_num - played_eval_num)

    if not force_llm and swing < EVAL_SWING_THRESHOLD:
        return {
            "played": played_san,
            "best": best_san,
            "eval_before": best_eval_str,
            "eval_after": played_eval_str,
            "swing": swing,
            "explanation": f"Routine/solid move (eval {played_eval_str}; best was {best_san} at {best_eval_str}).",
        }

    client = genai.Client(api_key=api_key)
    prompt = f"""You are a concise chess commentator. Explain why a move works or fails strictly using the Stockfish facts below. Do NOT invent moves outside these lines.

Side to move: {turn_color}
Played move: {played_san} (Eval after move: {played_eval_str})
Engine best move: {best_san} (Eval: {best_eval_str})
Best continuation: {best_line}
Opponent's best reply / refutation after {played_san}: {refutation_line}

Output:
1. One plain-English sentence (max 20 words) explaining why {played_san} works or doesn't work.
2. Note: (Include only if genuinely subtle/positional; 1 short sentence max.)
"""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return {
        "played": played_san,
        "best": best_san,
        "eval_before": best_eval_str,
        "eval_after": played_eval_str,
        "swing": swing,
        "explanation": response.text.strip(),
    }


def extract_round_id(url_or_id: str) -> str:
    match = re.search(r"([A-Za-z0-9]{8})/?$", url_or_id.strip().split("?")[0].split("#")[0])
    return match.group(1) if match else url_or_id.strip()


def fetch_latest_round_games(round_id: str) -> list[chess.pgn.Game]:
    url = f"https://lichess.org/api/broadcast/round/{round_id}.pgn"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    pgn_io = io.StringIO(r.text)
    games = []
    while True:
        game = chess.pgn.read_game(pgn_io)
        if game is None:
            break
        games.append(game)
    return games


# --- Streamlit UI ---
st.set_page_config(page_title="Chess Plain-English Explainer", layout="wide")
st.title("Chess Plain-English Explainer")

with st.sidebar:
    st.header("Settings")
    user_api_key = st.text_input(
        "Optional: Your own Gemini API key",
        type="password",
        help="Leave blank to use the site's built-in key.",
    )
    active_key = get_api_key(user_api_key)
    if not active_key:
        st.warning("No Gemini API key configured yet.")
    flip_board = st.checkbox("Flip board (Black's view)", value=False)

tab_live, tab_pgn = st.tabs(["Live Lichess Broadcast", "Upload PGN"])

with tab_live:
    round_input = st.text_input(
        "Lichess Broadcast Round URL or 8-char Round ID",
        placeholder="e.g. https://lichess.org/broadcast/.../G7tjsOmv or G7tjsOmv",
    )
    if st.button("Fetch Latest Round Games") and round_input:
        round_id = extract_round_id(round_input)
        try:
            games = fetch_latest_round_games(round_id)
            st.session_state["live_games"] = games
            st.success(f"Loaded {len(games)} games from round `{round_id}`.")
        except Exception as e:
            st.error(f"Could not fetch broadcast: {e}")

    if "live_games" in st.session_state and st.session_state["live_games"]:
        games = st.session_state["live_games"]
        labels = [
            f"{g.headers.get('White', '?')} vs {g.headers.get('Black', '?')}"
            for g in games
        ]
        choice = st.selectbox("Select a live game", range(len(labels)), format_func=lambda i: labels[i])
        game = games[choice]
        moves = list(game.mainline_moves())

        if moves:
            board_before = game.board()
            for m in moves[:-1]:
                board_before.push(m)
            last_move = moves[-1]
            last_san = board_before.san(last_move)

            board_after = board_before.copy()
            board_after.push(last_move)

            col_board, col_info = st.columns([1.1, 1])
            with col_board:
                render_board(board_after, last_move=last_move, flip=flip_board)
            with col_info:
                st.subheader(labels[choice])
                st.write(f"**Last move played:** `{last_san}` (Ply {len(moves)})")
                if st.button("Explain Last Move", key="explain_live"):
                    if not active_key:
                        st.error("Please add a Gemini API key in Settings (or Streamlit Secrets).")
                    else:
                        with st.spinner("Running Stockfish + Gemini..."):
                            res = analyze_and_explain(board_before, last_move, active_key, force_llm=True)
                        st.info(f"**Eval:** {res['eval_before']} → {res['eval_after']} | **Best:** `{res['best']}`")
                        st.write(res["explanation"])
        else:
            st.write("No moves played yet in this game.")

with tab_pgn:
    uploaded = st.file_uploader("Upload a .pgn file", type=["pgn"])
    if uploaded:
        pgn_text = uploaded.read().decode("utf-8", errors="ignore")
        pgn_io = io.StringIO(pgn_text)
        games = []
        while (g := chess.pgn.read_game(pgn_io)) is not None:
            games.append(g)

        if not games:
            st.warning("No valid games found in this PGN.")
        else:
            labels = [
                f"{g.headers.get('White', '?')} vs {g.headers.get('Black', '?')} ({g.headers.get('Result', '*')})"
                for g in games
            ]
            g_idx = st.selectbox("Choose a game", range(len(labels)), format_func=lambda i: labels[i], key="pgn_game")
            game = games[g_idx]
            moves = list(game.mainline_moves())

            ply = st.slider("Select move (half-move / ply)", 1, len(moves), len(moves))
            board_before = game.board()
            for m in moves[: ply - 1]:
                board_before.push(m)
            target_move = moves[ply - 1]
            target_san = board_before.san(target_move)

            board_after = board_before.copy()
            board_after.push(target_move)

            col_board, col_info = st.columns([1.1, 1])
            with col_board:
                render_board(board_after, last_move=target_move, flip=flip_board)
            with col_info:
                st.subheader(labels[g_idx])
                st.write(f"**Move {ply}:** `{target_san}`")
                if st.button("Explain This Move", key="explain_pgn"):
                    if not active_key:
                        st.error("Please add a Gemini API key in Settings (or Streamlit Secrets).")
                    else:
                        with st.spinner("Running Stockfish + Gemini..."):
                            res = analyze_and_explain(board_before, target_move, active_key, force_llm=True)
                        st.info(f"**Eval:** {res['eval_before']} → {res['eval_after']} | **Best:** `{res['best']}`")
                        st.write(res["explanation"])
