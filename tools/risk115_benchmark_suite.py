"""Frozen cases for the common 100-episode Risk115 benchmark."""
from dataclasses import dataclass

SUITE_ID = 'risk115-common100-v1'
NEAR_TRAFFIC_ETAS = (.65, 1.10, 1.55, 2.00)


@dataclass(frozen=True)
class Block:
    seed_start: int
    near: bool
    count: int = 20

    def seeds(self):
        return range(self.seed_start, self.seed_start + self.count)

    def eta(self, argument):
        if argument not in self.seeds():
            raise ValueError('Seed is not part of this block')
        return NEAR_TRAFFIC_ETAS[(argument - self.seed_start) % len(NEAR_TRAFFIC_ETAS)] if self.near else None


BLOCKS = {
    'normal_a': Block(91001, False), 'normal_b': Block(91021, False), 'normal_c': Block(91041, False),
    'near_a': Block(91061, True), 'near_b': Block(91081, True),
}
