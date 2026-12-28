"""Public FastSD experiment names and legacy CLI spellings."""

METHODS = ("ar", "standard_sd", "specedge_validate", "fastsd", "fastsd_noprefetch", "fastsd_lru", "fastsd_lru_noprefetch", "fastsd_fifo")
METHOD_ALIASES = {
    "target_only": "ar",
    "target-only": "ar",
    "sd-cpu": "standard_sd",
    "specedge": "specedge_validate",
    "fastsd_validate_predicted_pool": "fastsd",
    "fastsd_validate_predict_pool": "fastsd",
    "fastsd_validate_predicted_pool_no_prefetch": "fastsd_noprefetch",
    "fastsd_validate_predicted_pool_lru": "fastsd_lru",
    "fastsd_validate_predicted_pool_no_prefetch_lru": "fastsd_lru_noprefetch",
    "fastsd_validate_predicted_pool_fifo": "fastsd_fifo",
    "no_robin": "fastsd_fifo",
}


def canonical_method(name):
    return METHOD_ALIASES.get(name, name)


def fastsd_method(args):
    """Derive the run label from the effective options on either endpoint."""
    if args.scheduler_policy == "fifo":
        return "fastsd_fifo"
    name = "fastsd_lru" if args.kv_residency_victim_policy == "lru" else "fastsd"
    return name if args.kv_prefetch else name + "_noprefetch"
