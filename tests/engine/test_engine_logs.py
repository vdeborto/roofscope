"""What the bench reads from vLLM's log messages."""

import logging

from roofscope.engine.vllm.bench import MoEConfigLog


def test_kv_capacity_is_read_from_vllm_log():
    import logging

    from roofscope.engine.vllm.bench import KVCacheLog

    handler = KVCacheLog()
    logger = logging.getLogger(KVCacheLog.LOGGER)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        logger.info(
            "GPU KV cache size: 45,212 tokens, Maximum concurrency for 13,056 tokens per request: 3.46x"
        )
    finally:
        logger.removeHandler(handler)
    assert handler.tokens == 45212


def test_default_and_tuned_configurations_are_recorded_once():
    handler = MoEConfigLog()
    logger = logging.getLogger(MoEConfigLog.LOGGER)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        for _ in range(2):
            logger.warning(
                "Using default MoE config. Performance might be sub-optimal! Config file not found at /x.json"
            )
        logger.info(
            "Using configuration from %s for MoE layer.", "/r/E=128,N=704.json"
        )
        logger.info("unrelated")
    finally:
        logger.removeHandler(handler)
    assert handler.messages == [
        "Using default MoE config",
        "Using configuration from /r/E=128,N=704.json",
    ]
