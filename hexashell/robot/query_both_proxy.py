from . import both_proxy, query_proxy


class Robot(query_proxy.Robot, both_proxy.Robot):
    pass
