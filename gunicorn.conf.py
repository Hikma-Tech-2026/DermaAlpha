"""
gunicorn.conf.py — Loaded automatically by gunicorn from the project folder.
Starts loading the models as soon as the worker is up.
"""


def post_worker_init(worker):
    from app import start_warm_up

    start_warm_up()
