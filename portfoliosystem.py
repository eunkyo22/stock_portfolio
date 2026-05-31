"""
Stock Portfolio Management System
An Object-Oriented approach to managing investment portfolios.
"""

import abc
import datetime
from typing import List, Dict, Optional


# ─────────────────────────────────────────────
# 1. Abstract Base Class: Asset
# ─────────────────────────────────────────────
class Asset(abc.ABC):
    """Abstract base class representing any investable financial asset."""

    def __init__(self, ticker: str, name: str, current_price: float):
        self._ticker = ticker
        self._name = name
        self._current_price = current_price

    @property
    def ticker(self) -> str:
        return self._ticker

    @property
    def name(self) -> str:
        return self._name

    @property
    def current_price(self) -> float:
        return self._current_price

    @current_price.setter
    def current_price(self, price: float):
        if price <= 0:
            raise ValueError("Price must be positive.")
        self._current_price = price

    @property
    @abc.abstractmethod
    def asset_type(self) -> str:
        """Subclasses must define their asset type."""
        pass

    @abc.abstractmethod
    def get_info(self) -> str:
        """Subclasses must implement asset info display."""
        pass

    def __repr__(self):
        return f"{self.asset_type}({self._ticker})"


# ─────────────────────────────────────────────
# 2. Concrete Class: Stock (Is-A Asset)
# ─────────────────────────────────────────────
class Stock(Asset):
    """Represents an individual stock."""

    def __init__(self, ticker: str, name: str, sector: str, current_price: float):
        super().__init__(ticker, name, current_price)
        self._sector = sector

    @property
    def asset_type(self) -> str:
        return "Stock"

    @property
    def sector(self) -> str:
        return self._sector

    def get_info(self) -> str:
        return (f"[Stock] {self._name} ({self._ticker}) | "
                f"Sector: {self._sector} | Price: ${self._current_price:,.2f}")


# ─────────────────────────────────────────────
# 3. Concrete Class: ETF (Is-A Asset)
# ─────────────────────────────────────────────
class ETF(Asset):
    """Represents an Exchange-Traded Fund."""

    def __init__(self, ticker: str, name: str, expense_ratio: float, current_price: float):
        super().__init__(ticker, name, current_price)
        self._expense_ratio = expense_ratio

    @property
    def asset_type(self) -> str:
        return "ETF"

    @property
    def expense_ratio(self) -> float:
        return self._expense_ratio

    def get_info(self) -> str:
        return (f"[ETF]   {self._name} ({self._ticker}) | "
                f"Expense Ratio: {self._expense_ratio:.2f}% | Price: ${self._current_price:,.2f}")


# ─────────────────────────────────────────────
# 4. Position: Encapsulates a holding
# ─────────────────────────────────────────────
class Position:
    """Represents a holding of an asset (asset + quantity + average purchase price)."""

    def __init__(self, asset: Asset, quantity: float, purchase_price: float):
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")
        if purchase_price <= 0:
            raise ValueError("Purchase price must be positive.")
        self._asset = asset
        self._quantity = quantity
        self._purchase_price = purchase_price
        self._purchase_date = datetime.date.today()

    @property
    def asset(self) -> Asset:
        return self._asset

    @property
    def quantity(self) -> float:
        return self._quantity

    @property
    def cost_basis(self) -> float:
        return self._quantity * self._purchase_price

    @property
    def market_value(self) -> float:
        return self._quantity * self._asset.current_price

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def return_pct(self) -> float:
        return (self.unrealized_pnl / self.cost_basis) * 100

    def add_shares(self, quantity: float, price: float):
        """Add shares, recalculating weighted average purchase price."""
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")
        new_total_cost = self.cost_basis + quantity * price
        self._quantity += quantity
        self._purchase_price = new_total_cost / self._quantity

    def remove_shares(self, quantity: float):
        """Remove shares from this position."""
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")
        if quantity > self._quantity:
            raise ValueError(
                f"Cannot sell {quantity} shares; only {self._quantity:.0f} held for {self._asset.ticker}."
            )
        self._quantity -= quantity

    def __repr__(self):
        return (f"Position({self._asset.ticker}, qty={self._quantity}, "
                f"cost=${self.cost_basis:,.2f}, value=${self.market_value:,.2f}, "
                f"PnL={self.unrealized_pnl:+,.2f})")


# ─────────────────────────────────────────────
# 5. RiskAnalyzer: Strategy Pattern
# ─────────────────────────────────────────────
class RiskAnalyzer(abc.ABC):
    """Abstract strategy for portfolio risk analysis."""

    @abc.abstractmethod
    def analyze(self, positions: List[Position]) -> str:
        pass


class ConcentrationRisk(RiskAnalyzer):
    """Checks if any single position is over-concentrated."""

    def analyze(self, positions: List[Position]) -> str:
        total = sum(p.market_value for p in positions)
        if total == 0:
            return "No positions to analyze."
        results = []
        for p in positions:
            weight = (p.market_value / total) * 100
            if weight > 30:
                results.append(f"  [!]  {p.asset.ticker}: {weight:.1f}% (HIGH CONCENTRATION)")
            else:
                results.append(f"  [ ]  {p.asset.ticker}: {weight:.1f}%")
        return "Concentration Risk:\n" + "\n".join(results)


class SectorDiversificationRisk(RiskAnalyzer):
    """Checks sector diversification for Stock assets."""

    def analyze(self, positions: List[Position]) -> str:
        sector_values: Dict[str, float] = {}
        total = 0.0
        for p in positions:
            if isinstance(p.asset, Stock):
                sector = p.asset.sector
                sector_values[sector] = sector_values.get(sector, 0) + p.market_value
                total += p.market_value
        if total == 0:
            return "No stock positions for sector analysis."
        lines = ["Sector Diversification:"]
        for sector, val in sector_values.items():
            pct = (val / total) * 100
            lines.append(f"  {sector:<20} {pct:.1f}%")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# 6. Portfolio: Manager Object
# ─────────────────────────────────────────────
class Portfolio:
    """
    Manager object that orchestrates positions and analysis.
    Follows the Manager Object pattern from Lecture 5.
    """

    def __init__(self, owner: str, cash: float = 0.0):
        self._owner = owner
        self._cash = cash
        self._positions: List[Position] = []

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def total_cost_basis(self) -> float:
        return sum(p.cost_basis for p in self._positions)

    @property
    def total_market_value(self) -> float:
        return sum(p.market_value for p in self._positions)

    @property
    def total_unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self._positions)

    @property
    def total_return_pct(self) -> float:
        if self.total_cost_basis == 0:
            return 0.0
        return (self.total_unrealized_pnl / self.total_cost_basis) * 100

    def _find_position(self, ticker: str) -> Optional[Position]:
        for p in self._positions:
            if p.asset.ticker == ticker:
                return p
        return None

    def deposit(self, amount: float):
        """Deposit cash into the portfolio."""
        if amount <= 0:
            raise ValueError("Deposit amount must be positive.")
        self._cash += amount
        print(f"  [OK] Deposited ${amount:,.2f}  (Total Cash: ${self._cash:,.2f})")

    def withdraw(self, amount: float):
        """Withdraw cash from the portfolio."""
        if amount <= 0:
            raise ValueError("Withdrawal amount must be positive.")
        if amount > self._cash:
            raise ValueError(f"Insufficient cash. Have ${self._cash:,.2f}, requested ${amount:,.2f}")
        self._cash -= amount
        print(f"  [OK] Withdrew ${amount:,.2f}  (Total Cash: ${self._cash:,.2f})")

    def buy(self, asset: Asset, quantity: float):
        """Buy an asset at its current price. Merges into existing position if present."""
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")
        cost = asset.current_price * quantity
        if cost > self._cash:
            raise ValueError(f"Insufficient cash. Need ${cost:,.2f}, have ${self._cash:,.2f}")
        self._cash -= cost
        existing = self._find_position(asset.ticker)
        if existing:
            existing.add_shares(quantity, asset.current_price)
        else:
            self._positions.append(Position(asset, quantity, asset.current_price))
        print(f"  [OK] Bought {quantity:.0f} x {asset.ticker} @ ${asset.current_price:,.2f}  (Cost: ${cost:,.2f})")

    def sell(self, asset: Asset, quantity: float):
        """Sell shares of an asset at its current price."""
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")
        pos = self._find_position(asset.ticker)
        if pos is None:
            raise ValueError(f"No position found for {asset.ticker}.")
        proceeds = asset.current_price * quantity
        pos.remove_shares(quantity)
        if pos.quantity == 0:
            self._positions.remove(pos)
        self._cash += proceeds
        print(f"  [OK] Sold   {quantity:.0f} x {asset.ticker} @ ${asset.current_price:,.2f}  (Proceeds: ${proceeds:,.2f})")

    def run_analysis(self, analyzer: RiskAnalyzer) -> str:
        """Run a risk analysis strategy on current positions."""
        return analyzer.analyze(self._positions)

    def summary(self):
        """Print a full portfolio summary."""
        sep = "=" * 60
        print(f"\n{sep}")
        print(f"  PORTFOLIO SUMMARY - {self._owner}")
        print(sep)
        print(f"  {'Asset':<8} {'Type':<6} {'Qty':>5} {'Mkt Value':>12} {'PnL':>10} {'Ret%':>7}")
        print(f"  {'-'*55}")
        for p in self._positions:
            print(f"  {p.asset.ticker:<8} {p.asset.asset_type:<6} "
                  f"{p.quantity:>5.0f} "
                  f"${p.market_value:>10,.2f} "
                  f"{p.unrealized_pnl:>+10,.2f} "
                  f"{p.return_pct:>6.1f}%")
        print(f"  {'-'*55}")
        print(f"  {'TOTAL':<15} {'':>5} ${self.total_market_value:>10,.2f} "
              f"{self.total_unrealized_pnl:>+10,.2f} {self.total_return_pct:>6.1f}%")
        print(f"  Cash Balance:  ${self._cash:,.2f}")
        print(f"  Total Assets:  ${self.total_market_value + self._cash:,.2f}")
        print(sep)


# ─────────────────────────────────────────────
# 7. Demo / Usage
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Stock Portfolio Management System")
    print("="*60)

    # --- Create Assets ---
    aapl  = Stock("AAPL",  "Apple Inc.",         "Technology",  178.50)
    msft  = Stock("MSFT",  "Microsoft Corp.",    "Technology",  415.20)
    jpm   = Stock("JPM",   "JPMorgan Chase",     "Finance",     198.30)
    spy   = ETF(  "SPY",   "SPDR S&P 500 ETF",  0.09,          528.60)
    qqq   = ETF(  "QQQ",   "Invesco QQQ ETF",   0.20,          448.10)

    # --- Build Portfolio ---
    print("\n[1] Creating portfolio and depositing cash...")
    pf = Portfolio(owner="Lee Eunkyo")
    pf.deposit(100_000)

    print("\n[2] Buying assets...")
    pf.buy(aapl, 50)
    pf.buy(msft, 20)
    pf.buy(jpm,  30)
    pf.buy(spy,  40)
    pf.buy(qqq,  15)

    print("\n[2b] Buying more AAPL (tests position merge)...")
    pf.buy(aapl, 10)

    # --- Simulate price changes ---
    print("\n[3] Simulating market price changes...")
    aapl.current_price  = 195.00   # +9.2%
    msft.current_price  = 430.00   # +3.6%
    jpm.current_price   = 185.00   # -6.7%
    spy.current_price   = 545.00   # +3.1%
    qqq.current_price   = 465.00   # +3.8%
    print("  Price updates applied.")

    # --- Show Summary ---
    pf.summary()

    # --- Sell demo ---
    print("\n[3b] Selling 20 shares of JPM...")
    pf.sell(jpm, 20)

    # --- Risk Analysis ---
    print("\n[4] Running Risk Analysis...\n")
    print(pf.run_analysis(ConcentrationRisk()))
    print()
    print(pf.run_analysis(SectorDiversificationRisk()))

    # --- Asset info ---
    print("\n[5] Asset Details:")
    for asset in [aapl, msft, jpm, spy, qqq]:
        print(" ", asset.get_info())

    print("\n" + "="*60)
    print("="*60 + "\n")
