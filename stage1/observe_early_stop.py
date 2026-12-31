"""Stop after a specified number of optimizer updates without a new train-loss minimum."""
import math
from dataclasses import dataclass

@dataclass
class TrainPatience:
    patience: int = 10
    step: int = 0
    best_step: int = 0
    best_loss: float = math.inf

    @property
    def stale(self):
        return self.step - self.best_step

    @property
    def stopped(self):
        return self.stale >= self.patience

    def observe(self, step, loss):
        if self.patience < 1 or self.stopped or step != self.step+1 or not math.isfinite(loss):
            raise ValueError(f"Invalid train loss sequence at {step} after {self.step}")
        self.step = step
        if loss < self.best_loss:
            self.best_loss, self.best_step = loss,step
        return self.stopped

    def state(self):
        return dict(metric="train.caption_ce",step=self.step,best_loss=self.best_loss,
                    best_step=self.best_step,patience=self.patience,stale=self.stale,
                    should_stop=self.stopped)
