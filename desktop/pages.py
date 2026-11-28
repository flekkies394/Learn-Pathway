"""Registry of all pages shown in the navigation sidebar."""
from .pages_core import ImportPage, OverviewPage, ProfilePage, SupportPage
from .pages_other import AboutPage, DataPage, EvaluationPage
from .pages_research import DetectionPage, FairnessPage, PathwaysPage, StatesPage

PAGES = {
    "import": ImportPage, "overview": OverviewPage, "support": SupportPage,
    "profile": ProfilePage, "pathways": PathwaysPage, "states": StatesPage,
    "detection": DetectionPage, "fairness": FairnessPage, "evaluation": EvaluationPage,
    "data": DataPage, "about": AboutPage,
}
