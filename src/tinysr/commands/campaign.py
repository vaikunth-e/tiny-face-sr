"""Commands for campaign"""

from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    campaign = sub.add_parser(
        "campaign", help="explicit generative training campaign and full-output review"
    )
    ca = campaign.add_subparsers(dest="action", required=True)
    cp = ca.add_parser("plan")
    cp.add_argument("--output", type=Path, required=True)
    cp.add_argument("--seed", type=int, default=1337)
    cp.add_argument("--candidates", nargs="+")
    cv = ca.add_parser("assets")
    cv.add_argument("--vgg", type=Path, required=True)
    ci = ca.add_parser("identity-assets", help="fetch the two frozen face recognizers")
    ci.add_argument("--output", type=Path, required=True)
    ip = ca.add_parser(
        "identity-plan", help="fork matched identity comparisons from completed GANs"
    )
    ip.add_argument("--source", type=Path, required=True)
    ip.add_argument("--output", type=Path, required=True)
    ip.add_argument("--assets", type=Path, required=True)
    ip.add_argument("--scales", nargs="+", type=int, choices=(3, 8), default=[3, 8])
    ip.add_argument("--weight", type=float, default=0.05)
    ip.add_argument("--seed", type=int, default=1337)
    cd = ca.add_parser("audit")
    cd.add_argument("--data", type=Path, required=True)
    cd.add_argument("--output", type=Path, required=True)
    for action in ("run", "submit"):
        command = ca.add_parser(action)
        for key in ("plan", "root", "data", "audit", "vgg", "original"):
            command.add_argument("--" + key, type=Path, required=True)
        command.add_argument(
            "--open-ended",
            action="store_true",
            help="continue objective training until stopped by request",
        )
        command.add_argument(
            "--source-root",
            type=Path,
            help="reuse completed outputs in a separate run directory",
        )
        if action == "run":
            command.add_argument("--node", required=True)
            command.add_argument("--device", default="cuda")
            command.add_argument("--until-epoch", type=int)
        else:
            command.add_argument("--nodes", nargs="+")
            command.add_argument("--partition", default="gpu-highvram")
            command.add_argument("--constraint")
            command.add_argument("--account")
            command.add_argument("--time", default="5-00:00:00")
            command.add_argument("--dry-run", action="store_true")
            command.add_argument("--until-epoch", type=int)
    control = ca.add_parser("control")
    control.add_argument("--root", type=Path, required=True)
    control.add_argument("--node", required=True)
    # keep the stop/resume choice separate from the campaign subcommand
    control.add_argument(
        "--action", dest="control_action", choices=("stop", "resume"), required=True
    )
    capture = ca.add_parser(
        "capture", help="freeze matched checkpoint metrics and existing review images"
    )
    capture.add_argument("--plan", type=Path, required=True)
    capture.add_argument("--root", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--nodes", nargs="+", required=True)
    capture.add_argument("--step", type=int, default=400000)
    cs = ca.add_parser("status")
    cs.add_argument("--plan", type=Path, required=True)
    cs.add_argument("--root", type=Path, required=True)
    cr = ca.add_parser("review")
    cr.add_argument("--photos", type=Path, nargs="+", required=True)
    cr.add_argument("--checkpoint", type=Path, required=True)
    cr.add_argument("--output", type=Path, required=True)
    cr.add_argument("--device", default="auto")
    cr.add_argument("--roi", type=int, nargs=4)
    cf = ca.add_parser("preflight")
    cf.add_argument("--plan", type=Path, required=True)
    cf.add_argument("--vgg", type=Path, required=True)
    cf.add_argument("--output", type=Path, required=True)
    cf.add_argument("--device", default="cuda")
    cc = ca.add_parser("collect")
    cc.add_argument("--root", type=Path, required=True)
    cc.add_argument("--output", type=Path, required=True)


def handle(a):
    """Run the selected operation and return its process exit status"""
    from tinysr.training import campaign

    if a.action == "identity-assets":
        from tinysr.training.campaign_identity import fetch_assets

        fetch_assets(a.output)
    elif a.action == "identity-plan":
        from tinysr.training.campaign_identity_plan import prepare

        prepare(a.source, a.output, a.assets, a.scales, a.weight, a.seed)
    elif a.action == "control":
        from tinysr.training.campaign_progress import control

        control(a.root, a.node, a.control_action)
    elif a.action == "capture":
        from tinysr.evaluation.campaign_capture import capture

        capture(a.plan, a.root, a.output, a.nodes, a.step)
    elif a.action == "plan":
        campaign.make_plan(a.output, a.seed, a.candidates)
    elif a.action == "assets":
        from tinysr.training.campaign_losses import fetch_vgg
        from tinysr.training.campaign_metrics import fetch_metrics

        fetch_vgg(a.vgg)
        fetch_metrics(Path(a.vgg).parent)
    elif a.action == "audit":
        from tinysr.training.campaign_data import audit

        audit(a.data, a.output)
    elif a.action == "preflight":
        campaign.preflight(a.plan, a.vgg, a.output, a.device)
    elif a.action == "collect":
        campaign.collect(a.root, a.output)
    elif a.action == "run":
        return campaign.execute_node(
            a.plan,
            a.node,
            a.root,
            a.data,
            a.audit,
            a.vgg,
            a.original,
            a.device,
            a.until_epoch,
            a.open_ended,
            a.source_root,
        )
    elif a.action == "submit":
        campaign.submit(
            a.plan,
            a.root,
            a.data,
            a.audit,
            a.vgg,
            a.original,
            a.partition,
            a.constraint,
            a.account,
            a.time,
            a.dry_run,
            a.until_epoch,
            a.nodes,
            a.open_ended,
            a.source_root,
        )
    elif a.action == "status":
        campaign.status(a.plan, a.root)
    else:
        from tinysr.evaluation.campaign_review import local_review

        result = local_review(a.photos, a.checkpoint, a.output, a.device, a.roi)
        return 0 if result["status"] == "complete" else 1
    return 0
