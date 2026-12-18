"""movesim: play Feldenkrais lessons and movement instructions on a physics skeleton.

    uv run movesim lesson "Slowly let both knees go to the right, and come back."
    uv run movesim lesson path/to/lesson.txt
    uv run movesim play lessons/some-lesson.json      # a script you wrote or edited
    uv run movesim serve                              # the web player
    uv run movesim view                               # MuJoCo's interactive viewer
    uv run movesim validate                           # check the body against published data
    uv run movesim twin fit|cmu|compare ...           # a personal movement twin (docs/twin-protocol.md)
"""

import argparse
import functools
import http.server
import json
from pathlib import Path

from movesim.sim import ROOT

SCRIPTS = ROOT / "lessons"
WEB_LESSONS = ROOT / "web" / "lessons"
PORT = 8765


def url(slug, port=PORT):
    return f"http://127.0.0.1:{port}/web/player.html?lesson={slug}"


def play_script(script, slug):
    from movesim.lesson import play, write_index

    print(f"Simulating {len(script['steps'])} steps…")
    meta = play(script, WEB_LESSONS / slug)
    write_index(WEB_LESSONS)
    print(f"Done: {meta['seconds']:.0f} s of movement. Watch it at {url(slug)}  (run `uv run movesim serve` first)")


def cmd_lesson(args):
    from dotenv import load_dotenv

    from movesim.lesson import slug as make_slug
    from movesim.translate import translate

    load_dotenv(ROOT / ".env")
    source = Path(args.text)
    text = source.read_text() if source.suffix in (".txt", ".md") and source.exists() else args.text
    print("Translating with Claude…")
    script = translate(text)
    name = args.name or make_slug(script["title"])
    SCRIPTS.mkdir(exist_ok=True)
    path = SCRIPTS / f"{name}.json"
    path.write_text(json.dumps(script, indent=2, ensure_ascii=False))
    print(f"Script: {path.relative_to(ROOT)} ({len(script['steps'])} steps)")
    for item in script.get("not_shown", []):
        print(f"  not shown: {item}")
    play_script(script, name)


def cmd_play(args):
    from movesim.lesson import load_script

    path = Path(args.script)
    play_script(load_script(path), args.name or path.stem)


def cmd_serve(args):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Web player at http://127.0.0.1:{args.port}/web/  (Ctrl+C to stop)")
        server.serve_forever()


def cmd_view(args):
    from movesim import view

    view.main()


def cmd_validate(args):
    from movesim import validate

    validate.main()


def cmd_build(args):
    from movesim import build_model

    build_model.main()


def cmd_twin_fit(args):
    from movesim.twin import pipeline as PL, session, video

    cams = video.cameras(args.calibration, args.cameras)
    if len(cams) != len(args.landmarks):
        raise SystemExit(f"{len(args.landmarks)} landmark files but {len(cams)} cameras: name them with --cameras")
    uv, seen, fps = video.load_landmarks(args.landmarks)
    X, ok = PL.from_detections(cams, uv, seen, fps)
    name = args.name or Path(args.out).name
    body, spec, model, s, dyn, summary = session.build_session(X, ok, video.NAMES, fps, "video", args.mass,
                                                               args.height, title=args.title or name)
    out, web = session.save(args.out, name, spec, body, s, X, ok, summary)
    report_fit(out, web, summary)


def cmd_twin_cmu(args):
    from movesim.twin import cmu, evaluate, session

    limit = {j: args.restrict for j in evaluate.RESTRICT} if args.restrict else None
    pts, names, fps, _ = cmu.load(args.clip, limit=limit)
    if args.seconds:
        pts = pts[: int(args.seconds * fps)]
    X, ok = evaluate.video_points(pts, names, fps, evaluate.NOISE[args.noise], args.seed)
    name = args.name or Path(args.out).name
    body, spec, model, s, dyn, summary = session.build_session(X, ok, names, fps, "joint_centres", args.mass,
                                                               title=args.title or name)
    out, web = session.save(args.out, name, spec, body, s, X, ok, summary)
    report_fit(out, web, summary)


def report_fit(out, web, summary):
    print(f"Twin: {summary['twin_height_m']:.2f} m, {summary['mass_kg']:.0f} kg; follows the points within "
          f"{summary['fit_residual_mm']:.0f} mm (median). Saved in {out}.")
    for w in summary["warnings"]:
        print("  warning:", w)
    print(f"Watch it: {url(web.name)}  (run `uv run movesim serve` first)")


def cmd_twin_compare(args):
    from movesim.twin import session

    text = session.compare(args.before, args.after)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(prog="movesim", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("lesson", help="translate lesson text with Claude and simulate it")
    p.add_argument("text", help="the lesson or instruction, or a .txt/.md file holding it")
    p.add_argument("--name", help="file name for the script and the player (default: from the title)")
    p.set_defaults(func=cmd_lesson)
    p = sub.add_parser("play", help="simulate a movement script (JSON)")
    p.add_argument("script")
    p.add_argument("--name")
    p.set_defaults(func=cmd_play)
    p = sub.add_parser("serve", help="serve the web player")
    p.add_argument("--port", type=int, default=PORT)
    p.set_defaults(func=cmd_serve)
    sub.add_parser("view", help="open MuJoCo's interactive viewer").set_defaults(func=cmd_view)
    sub.add_parser("validate", help="check the body against published measurements").set_defaults(func=cmd_validate)
    sub.add_parser("build", help="rebuild the model from the anatomy tables and settle it").set_defaults(func=cmd_build)
    twin = sub.add_parser("twin", help="a personal movement twin from video").add_subparsers(required=True)
    p = twin.add_parser("fit", help="build a twin from landmark files of two or more calibrated cameras")
    p.add_argument("--landmarks", nargs="+", required=True, help=".npz files from tools/detect_video.py, one per camera")
    p.add_argument("--calibration", required=True, help="cameras: Pose2Sim .toml or Qualisys .qca.txt, same order")
    p.add_argument("--cameras", nargs="+", help="the calibration's cameras to use, by name, in landmark order")
    p.add_argument("--mass", type=float, default=70.0, help="body mass, kg")
    p.add_argument("--height", type=float, help="height as the person knows it, m (a check)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--name")
    p.add_argument("--title")
    p.set_defaults(func=cmd_twin_fit)
    p = twin.add_parser("cmu", help="the same from a CMU motion-capture clip filmed by simulated phones")
    p.add_argument("clip", help="a skeleton .glb from codepawl/cmu-mocap-glb")
    p.add_argument("--noise", choices=["none", "good", "typical", "poor"], default="typical")
    p.add_argument("--restrict", type=float, help="scale hip and back rotations, e.g. 0.8 for a stiffer 'before'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seconds", type=float)
    p.add_argument("--mass", type=float, default=70.0)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--name")
    p.add_argument("--title")
    p.set_defaults(func=cmd_twin_cmu)
    p = twin.add_parser("compare", help="before/after report of two sessions")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("-o", "--out", help="write the report (markdown) here too")
    p.set_defaults(func=cmd_twin_compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
