"""Expose the same optional measurement conditions with the two-arm proxy."""

from . import both_proxy, physical_proxy


class Robot(physical_proxy.Robot, both_proxy.Robot):
    pass
