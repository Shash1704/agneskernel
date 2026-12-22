"""Verification fleet (M15): the same approved kernel, re-verified on several machines.

    protocol.py     what coordinator and worker send each other, and the check itself
    coordinator.py  server side: workers, job queue, results, who may call what
    worker.py       `cli worker` (polls a server) and `cli fleet-run` (offline, to a file)
"""
