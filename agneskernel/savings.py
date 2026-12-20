"""What a verified speedup is worth per year: the savings calculator on /board (M11).

    saving_fraction = op_share * (1 - 1 / speedup)            (Amdahl's law)
    money_saved     = compute_bill * saving_fraction

`op_share` is the fraction of the compute bill spent inside this operator. Only that part
gets faster; the rest of the job is unchanged, which is why the saving is far below the
speedup. Example: share 0.2, speedup 1.5, bill 1,000,000 -> 0.2 * (1/3) * 1,000,000 = 66,667.

Assumptions, stated on the page too: the bill scales with compute time, and the speedup
measured on our machine holds on yours. Energy (kWh) is estimated the same way, from your
bill in kWh or from your bill divided by your price per kWh; it is not measured (RAPL is not
available on the demo Mac). A speedup below 1 is a slowdown: the result is a loss, reported
as a negative saving, never hidden.
"""

from __future__ import annotations

import math

from pydantic import BaseModel


class Savings(BaseModel):
    compute_bill: float
    op_share: float
    speedup: float
    saving_fraction: float          # of the whole bill; negative for a slowdown
    money_saved: float              # negative = a loss
    kwh_saved: float | None = None  # None without bill_kwh or price_per_kwh
    loss: bool = False

    def describe(self) -> str:
        verb = "costs" if self.loss else "saves"
        energy = f", about {abs(self.kwh_saved):,.0f} kWh" if self.kwh_saved is not None else ""
        return (f"A {self.speedup:g}x speedup on {self.op_share:.0%} of a {self.compute_bill:,.0f} yearly bill "
                f"{verb} {abs(self.money_saved):,.0f} a year ({abs(self.saving_fraction):.1%} of the bill{energy}).")


def _number(name: str, value: float, *, low: float, high: float = math.inf, low_ok: bool = True) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}.") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number.")
    if v < low or (v == low and not low_ok) or v > high:
        rng = f"{'at least' if low_ok else 'more than'} {low:g}" + (f" and at most {high:g}" if high < math.inf else "")
        raise ValueError(f"{name} must be {rng}; got {v:g}.")
    return v


def yearly_savings(compute_bill: float, op_share: float, speedup: float,
                   price_per_kwh: float | None = None, bill_kwh: float | None = None) -> Savings:
    """Yearly saving from speeding up one operator. Raises ValueError with a readable message
    for impossible inputs (negative bill, share outside 0-1, speedup <= 0, ...)."""
    bill = _number("The yearly compute bill", compute_bill, low=0)
    share = _number("The operator's share of the bill", op_share, low=0, high=1)
    s = _number("The speedup", speedup, low=0, low_ok=False)
    fraction = share * (1 - 1 / s)
    kwh = None
    if bill_kwh is not None:
        kwh = _number("The bill in kWh", bill_kwh, low=0) * fraction
    elif price_per_kwh is not None:
        kwh = bill / _number("The price per kWh", price_per_kwh, low=0, low_ok=False) * fraction
    return Savings(compute_bill=bill, op_share=share, speedup=s, saving_fraction=fraction,
                   money_saved=bill * fraction, kwh_saved=kwh, loss=fraction < 0)
