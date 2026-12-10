from .culture import Cultures
from .disease import Disease
from .environment import Environment
from .farming import Farming
from .government import Government
from .mining import Mining
from .population import Population
from .religion import Religion
from .rulers import Rulers
from .settlements import Settlements
from .states import States
from .technology import Technology
from .trade import Trade


def default_systems():
    """The systems of a standard run, in the order they run each year."""
    return [Environment(), Farming(), Population(), Cultures(), Settlements(), Mining(), States(), Rulers(), Government(), Technology(), Trade(), Religion(), Disease()]
