import base64
import io
import os
import re
import time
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


def format_moves_from_board(start_board: chess.Board, moves: list[chess.Move]) -> tuple[list[str], str]:
    """Formats a sequence of moves into dropdown labels and a numbered PGN-style string."""
    board = start_board.copy()
    labeled_moves = []
    pgn_pairs = []
    for move in moves:
        san = board.san(move)
        move_num = board.fullmove_number
        if board.turn == chess.WHITE:
            labeled_moves.append(f"{move_num}. {san}")
            pgn_pairs.append(f"{move_num}. {san}")
        else:
            labeled_moves.append(f"{move_num}... {san}")
            if pgn_pairs:
                pgn_pairs[-1] += f" {san}"
            else:
                pgn_pairs.append(f"{move_num}... {san}")
        board.push(move)
    return labeled_moves, "  ".join(pgn_pairs)


def get_move_history(game: chess.pgn.Game) -> tuple[list[str], str]:
    return format_moves_from_board(game.board(), list(game.mainline_moves()))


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


def fetch_lichess_from_url(url_or_id: str) -> tuple[list[chess.pgn.Game], str]:
    """Detects single Lichess game URLs, broadcast round URLs, or broadcast game URLs."""
    raw = url_or_id.strip()
    clean = raw.split("?")[0].split("#")[0].rstrip("/")

    # Case 1: Broadcast URL — with optional specific Game ID at the end
    # e.g. .../round-3/Jn7rXaVo  OR  .../round-3/Jn7rXaVo/MvSfYftO
    if "/broadcast/" in clean:
        ids = re.findall(r"/([A-Za-z0-9]{8})", clean)
        if not ids:
            raise ValueError("Could not find an 8-character Broadcast Round ID in that URL.")
        if len(ids) >= 2:
            round_id, target_game_id = ids[-2], ids[-1]
        else:
            round_id, target_game_id = ids[-1], None

        url = f"https://lichess.org/api/broadcast/round/{round_id}.pgn"
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        pgn_io = io.StringIO(r.text)
        games = []
        while (g := chess.pgn.read_game(pgn_io)) is not None:
            games.append(g)

        if target_game_id:
            # Try matching the specific broadcast game via its Lichess GameURL header
            matched = [
                g for g in games
                if target_game_id in g.headers.get("GameURL", "")
                or target_game_id in g.headers.get("Site", "")
            ]
            if matched:
                return matched, f"Loaded specific broadcast game `{target_game_id}`."

        return games, f"Loaded {len(games)} games from broadcast round `{round_id}`."

    # Case 2: Single regular Lichess game URL (e.g. https://lichess.org/AbCdEfGh)
    game_match = re.search(r"lichess\.org/([A-Za-z0-9]{8})", clean)
    if game_match:
        game_id = game_match.group(1)
        url = f"https://lichess.org/game/export/{game_id}?clocks=false&evals=false&opening=true"
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        game = chess.pgn.read_game(io.StringIO(r.text))
        if not game:
            raise ValueError(f"No PGN returned for game `{game_id}`.")
        return [game], f"Loaded single game `{game_id}`."

    # Case 3: Plain 8-char ID pasted directly — try single game first, then broadcast round
    id_match = re.fullmatch(r"[A-Za-z0-9]{8}", clean)
    if id_match:
        obj_id = id_match.group(0)
        r_game = requests.get(
            f"https://lichess.org/game/export/{obj_id}?clocks=false&evals=false&opening=true",
            timeout=15,
        )
        if r_game.status_code == 200 and r_game.text.strip():
            game = chess.pgn.read_game(io.StringIO(r_game.text))
            if game:
                return [game], f"Loaded single game `{obj_id}`."
        r_bc = requests.get(f"https://lichess.org/api/broadcast/round/{obj_id}.pgn", timeout=15)
        r_bc.raise_for_status()
        pgn_io = io.StringIO(r_bc.text)
        games = []
        while (g := chess.pgn.read_game(pgn_io)) is not None:
            games.append(g)
        return games, f"Loaded {len(games)} games from broadcast round `{obj_id}`."

    raise ValueError("Please paste a valid Lichess game URL, broadcast round URL, or 8-character ID.")


def render_variation_controls(base_board: chess.Board, state_key: str):
    """Lets users play custom 'what-if' moves from any board position."""
    if state_key not in st.session_state:
        st.session_state[state_key] = []
    var_ucis: list[str] = st.session_state[state_key]

    board_before_last = base_board.copy()
    current_board = base_board.copy()
    var_moves: list[chess.Move] = []
    for uci in var_ucis:
        m = chess.Move.from_uci(uci)
        if m in current_board.legal_moves:
            board_before_last = current_board.copy()
            current_board.push(m)
            var_moves.append(m)

    st.markdown("##### Try Your Own Moves")
    if var_moves:
        _, var_pgn = format_moves_from_board(base_board, var_moves)
        st.caption(f"Custom line: `{var_pgn}`")

    legal_map = {current_board.san(m): m for m in current_board.legal_moves}
    legal_sans = sorted(legal_map.keys())

    if legal_sans:
        col_pick, col_btn = st.columns([2, 1])
        with col_pick:
            chosen_san = st.selectbox(
                "Pick a legal move",
                legal_sans,
                key=f"{state_key}_pick",
                label_visibility="collapsed",
            )
        with col_btn:
            if st.button("Play Selected", key=f"{state_key}_play_sel", use_container_width=True):
                st.session_state[state_key].append(legal_map[chosen_san].uci())
                st.rerun()

        with st.form(f"{state_key}_form", clear_on_submit=True):
            c_txt, c_sub = st.columns([2, 1])
            with c_txt:
                typed_san = st.text_input(
                    "Or type a move (e.g. Nf3, exd5, O-O)",
                    placeholder="Type move (e.g. Nf3, O-O)",
                    label_visibility="collapsed",
                )
            with c_sub:
                submitted = st.form_submit_button("Play Typed", use_container_width=True)
            if submitted and typed_san.strip():
                try:
                    parsed = current_board.parse_san(typed_san.strip())
                    st.session_state[state_key].append(parsed.uci())
                    st.rerun()
                except Exception:
                    st.error(f"`{typed_san.strip()}` is not a legal move here.")
    else:
        if current_board.is_checkmate():
            st.warning("Checkmate!")
        else:
            st.info("Stalemate / Game over.")

    col_u, col_r = st.columns(2)
    with col_u:
        if st.button("Undo Move", key=f"{state_key}_undo", disabled=not var_moves, use_container_width=True):
            st.session_state[state_key].pop()
            st.rerun()
    with col_r:
        if st.button("Reset Line", key=f"{state_key}_reset", disabled=not var_moves, use_container_width=True):
            st.session_state[state_key] = []
            st.rerun()

    return current_board, board_before_last, var_moves


def render_game_explorer(game: chess.pgn.Game, title: str, key_prefix: str, active_key: str, flip_board: bool):
    """Shared UI with Play/Pause, Reset to start, clickable move list, custom moves, and explanations."""
    moves = list(game.mainline_moves())
    if not moves:
        st.write("No moves played yet in this game.")
        return

    labeled_moves, _ = get_move_history(game)

    # Track current ply (0 = initial starting board, 1..len(moves) = after each move)
    ply_key = f"{key_prefix}_ply"
    play_key = f"{key_prefix}_playing"
    if ply_key not in st.session_state or st.session_state[ply_key] > len(moves):
        st.session_state[ply_key] = len(moves)
    if play_key not in st.session_state:
        st.session_state[play_key] = False

    # --- Playback Controls: Reset | Prev | Play/Pause | Next | Slider | Speed ---
    c_rst, c_prev, c_play, c_next, c_sld, c_spd = st.columns([0.9, 0.55, 1.0, 0.55, 2.6, 1.0])

    with c_rst:
        if st.button("⏮ Reset", key=f"{key_prefix}_reset_board", use_container_width=True):
            st.session_state[play_key] = False
            st.session_state[ply_key] = 0
            st.rerun()
    with c_prev:
        if st.button("◀", key=f"{key_prefix}_prev", disabled=st.session_state[ply_key] <= 0, use_container_width=True):
            st.session_state[play_key] = False
            st.session_state[ply_key] -= 1
            st.rerun()
    with c_play:
        if st.session_state[play_key]:
            if st.button("⏸ Pause", key=f"{key_prefix}_pause", type="primary", use_container_width=True):
                st.session_state[play_key] = False
                st.rerun()
        else:
            if st.button("▶ Play", key=f"{key_prefix}_play", use_container_width=True):
                if st.session_state[ply_key] >= len(moves):
                    st.session_state[ply_key] = 0  # Auto-restart from beginning if at the end
                st.session_state[play_key] = True
                st.rerun()
    with c_next:
        if st.button("▶|", key=f"{key_prefix}_next", disabled=st.session_state[ply_key] >= len(moves), use_container_width=True):
            st.session_state[play_key] = False
            st.session_state[ply_key] += 1
            st.rerun()
    with c_sld:
        slider_ply = st.slider(
            "Scrub through moves",
            0,
            len(moves),
            st.session_state[ply_key],
            key=f"{key_prefix}_slider_{st.session_state[ply_key]}",
            label_visibility="collapsed",
        )
        if slider_ply != st.session_state[ply_key]:
            st.session_state[play_key] = False
            st.session_state[ply_key] = slider_ply
            st.rerun()
    with c_spd:
        speed_sec = st.selectbox(
            "Speed",
            [0.5, 1.0, 1.5, 2.0],
            index=1,
            format_func=lambda s: f"{s}s / move",
            key=f"{key_prefix}_speed",
            label_visibility="collapsed",
        )

    current_ply = st.session_state[ply_key]

    # Build board state for current_ply
    if current_ply == 0:
        game_board_before = game.board()
        game_board_after = game.board()
        game_move = None
        game_label = "Initial Board (Start Position)"
    else:
        chosen_idx = current_ply - 1
        game_board_before = game.board()
        for m in moves[:chosen_idx]:
            game_board_before.push(m)
        game_move = moves[chosen_idx]
        game_label = labeled_moves[chosen_idx]
        game_board_after = game_board_before.copy()
        game_board_after.push(game_move)

    var_key = f"{key_prefix}_var_{current_ply}"

    col_board, col_info = st.columns([1.1, 1])

    with col_info:
        st.subheader(title)

        # --- Clickable Move List ---
        with st.container(height=260, border=True):
            start_turn = game.board().turn
            rows = []
            i = 0
            if start_turn == chess.BLACK and moves:
                rows.append((game.board().fullmove_number, None, 0))
                i = 1
            while i < len(moves):
                w_idx = i
                b_idx = i + 1 if i + 1 < len(moves) else None
                move_num = game.board().fullmove_number + (i // 2) + (1 if start_turn == chess.BLACK else 0)
                rows.append((move_num, w_idx, b_idx))
                i += 2

            for move_num, w_idx, b_idx in rows:
                c_num, c_w, c_b = st.columns([0.5, 1.5, 1.5])
                with c_num:
                    st.markdown(f"<div style='padding-top:6px; color:gray; font-size:0.9em;'>{move_num}.</div>", unsafe_allow_html=True)
                with c_w:
                    if w_idx is not None:
                        w_san = labeled_moves[w_idx].split(" ", 1)[1]
                        is_active = (w_idx + 1 == current_ply)
                        if st.button(
                            w_san,
                            key=f"{key_prefix}_mv_{w_idx}",
                            type="primary" if is_active else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state[play_key] = False
                            st.session_state[ply_key] = w_idx + 1
                            st.rerun()
                with c_b:
                    if b_idx is not None:
                        b_san = labeled_moves[b_idx].split(" ", 1)[1]
                        is_active = (b_idx + 1 == current_ply)
                        if st.button(
                            b_san,
                            key=f"{key_prefix}_mv_{b_idx}",
                            type="primary" if is_active else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state[play_key] = False
                            st.session_state[ply_key] = b_idx + 1
                            st.rerun()

        st.write(f"**Current position:** `{game_label}`")
        current_board, var_board_before, var_moves = render_variation_controls(game_board_after, var_key)

        if var_moves:
            explain_label = f"Explain My Move ({var_board_before.san(var_moves[-1])})"
            target_before = var_board_before
            target_move = var_moves[-1]
        elif game_move is not None:
            explain_label = f"Explain {game_label}"
            target_before = game_board_before
            target_move = game_move
        else:
            explain_label = None

        if explain_label:
            if st.button(explain_label, key=f"{key_prefix}_explain", type="primary", use_container_width=True):
                st.session_state[play_key] = False
                if not active_key:
                    st.error("Please add a Gemini API key in Settings (or Streamlit Secrets).")
                else:
                    with st.spinner("Running Stockfish + Gemini..."):
                        res = analyze_and_explain(target_before, target_move, active_key, force_llm=True)
                    st.info(f"**Eval:** {res['eval_before']} → {res['eval_after']} | **Best:** `{res['best']}`")
                    st.write(res["explanation"])
        else:
            st.caption("Click **▶ Play**, **▶|**, or any move above to start exploring.")

    with col_board:
        display_last = var_moves[-1] if var_moves else game_move
        render_board(current_board, last_move=display_last, flip=flip_board)

    # --- Auto-advance loop when Play is active ---
    if st.session_state[play_key]:
        if current_ply < len(moves):
            time.sleep(speed_sec)
            st.session_state[ply_key] += 1
            st.rerun()
        else:
            st.session_state[play_key] = False
            st.rerun()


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

tab_live, tab_pgn, tab_sandbox = st.tabs(["Lichess URL / Broadcast", "Upload PGN", "Analysis Board (Sandbox)"])

with tab_live:
    round_input = st.text_input(
        "Paste a Lichess Game URL, Broadcast Round URL, or 8-char ID",
        placeholder="e.g. https://lichess.org/AbCdEfGh or https://lichess.org/broadcast/.../G7tjsOmv",
    )
    if st.button("Fetch from Lichess") and round_input:
        try:
            games, msg = fetch_lichess_from_url(round_input)
            st.session_state["live_games"] = games
            st.success(msg)
        except Exception as e:
            st.error(f"Could not fetch from Lichess: {e}")

    if "live_games" in st.session_state and st.session_state["live_games"]:
        games = st.session_state["live_games"]
        labels = [
            f"{g.headers.get('White', '?')} vs {g.headers.get('Black', '?')}"
            for g in games
        ]
        # Skip the game dropdown if only a single game was fetched
        if len(games) == 1:
            choice = 0
        else:
            choice = st.selectbox("Select a game", range(len(labels)), format_func=lambda i: labels[i])
        render_game_explorer(games[choice], labels[choice], f"live_{choice}", active_key, flip_board)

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
            render_game_explorer(games[g_idx], labels[g_idx], f"pgn_{g_idx}", active_key, flip_board)

with tab_sandbox:
    fen_input = st.text_input(
        "Starting FEN (leave blank for standard starting position)",
        value="",
        placeholder="e.g. rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    )
    try:
        sandbox_base = chess.Board(fen_input.strip()) if fen_input.strip() else chess.Board()
        sandbox_key = f"sandbox_var_{sandbox_base.fen()}"
        col_sb_board, col_sb_info = st.columns([1.1, 1])
        with col_sb_info:
            st.subheader("Free Analysis Board")
            sb_board, sb_before, sb_moves = render_variation_controls(sandbox_base, sandbox_key)
            if sb_moves:
                sb_last_san = sb_before.san(sb_moves[-1])
                if st.button(f"Explain {sb_last_san}", key="sandbox_explain", type="primary", use_container_width=True):
                    if not active_key:
                        st.error("Please add a Gemini API key in Settings (or Streamlit Secrets).")
                    else:
                        with st.spinner("Running Stockfish + Gemini..."):
                            res = analyze_and_explain(sb_before, sb_moves[-1], active_key, force_llm=True)
                        st.info(f"**Eval:** {res['eval_before']} → {res['eval_after']} | **Best:** `{res['best']}`")
                        st.write(res["explanation"])
            else:
                st.caption("Play a move to analyze and get a plain-English explanation.")
        with col_sb_board:
            render_board(sb_board, last_move=sb_moves[-1] if sb_moves else None, flip=flip_board)
    except ValueError:
        st.error("Invalid FEN string. Please check and try again.")
