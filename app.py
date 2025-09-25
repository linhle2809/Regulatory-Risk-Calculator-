import os, json, yaml, datetime, re, logging, smtplib
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from openai import OpenAI
from typing import List, Dict, Tuple, Optional
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = OpenAI()

# ---------------- CONFIGURATION ----------------
class Config:
    MAX_POLICIES = 300
    EMBEDDING_MODEL = "text-embedding-3-small"
    GPT_MODEL = "gpt-4o-mini"
    CACHE_TTL = 3600
    FEEDBACK_EMAIL = "lbkl280902@gmail.com"
    SMTP_SERVER = "smtp.gmail.com"
    SMTP_PORT = 587

# ---------------- GLOBAL STYLING ----------------
st.set_page_config(page_title="Regulatory Risk Scorer", layout="wide")
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
        background-color: #0A0A0A !important;
        color: #FFFFFF !important;
    }

    .metric-card {
        background: linear-gradient(135deg, #1E1E1E 0%, #2A2A2A 100%);
        border: 1px solid #333333;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #00D4FF;
        margin: 0;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #CCCCCC;
        margin-top: 5px;
    }

    .risk-high { color: #FF4444 !important; }
    .risk-medium { color: #FFA500 !important; }
    .risk-low { color: #00CC66 !important; }
    
    .demo-box {
        background: #1E1E1E;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    
    .feedback-section {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #333;
        border-radius: 10px;
        padding: 20px;
        margin: 20px 0;
    }
    
    .feedback-success {
        background: #1a3a1a;
        border: 1px solid #2e7d32;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    
    .feedback-error {
        background: #3a1a1a;
        border: 1px solid #7d322e;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    
    .stButton button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- PATHS ----------------
DATA_DIR = Path(__file__).parent / "data"
PROFILE_PATH = DATA_DIR / "company_profile.json"
POLICIES_PATH = DATA_DIR / "us_policies.json"
RULES_PATH = DATA_DIR / "rules.yaml"

DATA_DIR.mkdir(exist_ok=True)

# ---------------- VALUE LABELS ----------------
VALUE_LABELS = {
    "privacy": "Privacy",
    "open_internet": "Open Internet",
    "worker_safety": "Worker Safety",
    "sustainability": "Sustainability",
    "ai_ethics": "AI Ethics",
    "financial_compliance": "Financial Compliance",
    "intellectual_property": "Intellectual Property",
    "climate": "Climate",
}

# ---------------- NAICS INDUSTRY MAPPING ----------------
NAICS_INDUSTRY_MAPPING = {
    "51": {
        "name": "Technology & Information",
        "keywords": [
            "artificial intelligence", "machine learning", "algorithm", "data processing",
            "cloud computing", "software", "technology", "digital platform", "ai system",
            "automated decision", "neural network", "computer vision", "natural language",
            "privacy", "data protection", "encryption", "cybersecurity", "data breach",
            "social media", "online platform", "digital service", "internet", "broadband",
            "telecommunications", "5g", "wireless", "satellite", "data center", "server",
            "programming", "coding", "developer", "api", "interface", "digital content",
            "streaming", "video game", "entertainment software", "database", "analytics"
        ],
        "weight": 0.8
    },
    "52": {
        "name": "Finance & Insurance",
        "keywords": [
            "financial", "banking", "cryptocurrency", "fintech", "loan", "credit",
            "investment", "securities", "capital", "lending", "payment system",
            "digital asset", "blockchain", "bank", "mortgage", "insurance", "pay",
            "payment", "transaction", "money transfer", "digital wallet", "stock",
            "bond", "trading", "exchange", "hedge fund", "private equity", "venture capital",
            "audit", "accounting", "tax", "compliance", "anti-money laundering", "fraud",
            "credit score", "credit report", "debt", "interest rate", "forex", "derivative"
        ],
        "weight": 0.8
    },
    "53": {
        "name": "Real Estate",
        "keywords": [
            "real estate", "property", "housing", "mortgage", "rent", "lease",
            "landlord", "tenant", "zoning", "construction", "development",
            "commercial property", "residential", "apartment", "condominium",
            "real estate investment", "reit", "property tax", "title", "deed"
        ],
        "weight": 0.7
    },
    "54": {
        "name": "Professional Services",
        "keywords": [
            "consulting", "professional service", "legal", "accounting", "architecture",
            "engineering", "design", "management", "business service", "consultant",
            "advisory", "contract", "agreement", "compliance", "regulation", "standard"
        ],
        "weight": 0.6
    },
    "62": {
        "name": "Healthcare",
        "keywords": [
            "healthcare", "medical", "patient", "hipaa", "health data", "telemedicine",
            "pharmaceutical", "clinical", "treatment", "diagnostic", "hospital",
            "doctor", "nurse", "medicare", "medicaid", "insurance", "prescription",
            "drug", "vaccine", "medical device", "health record", "privacy", "consent"
        ],
        "weight": 0.8
    },
    "44-45": {
        "name": "Retail Trade",
        "keywords": [
            "retail", "e-commerce", "consumer", "marketplace", "advertising",
            "customer data", "online sales", "distribution", "store", "shop",
            "merchandise", "inventory", "point of sale", "payment", "credit card",
            "shopping", "buy", "purchase", "return", "warranty", "consumer protection"
        ],
        "weight": 0.7
    },
    "31-33": {
        "name": "Manufacturing",
        "keywords": [
            "manufacturing", "industrial", "production", "supply chain", "automation",
            "factory", "assembly", "logistics", "quality control", "safety standard",
            "equipment", "machine", "robot", "automation", "production line", "inventory"
        ],
        "weight": 0.7
    },
    "22": {
        "name": "Utilities & Energy",
        "keywords": [
            "utility", "energy", "electric", "power", "water", "gas", "solar", "wind",
            "nuclear", "renewable", "grid", "infrastructure", "emission", "carbon",
            "climate", "sustainability", "environment", "conservation", "efficiency"
        ],
        "weight": 0.7
    }
}

# ---------------- FEEDBACK SYSTEM ----------------
class FeedbackSystem:
    def __init__(self):
        self.feedback_file = DATA_DIR / "feedback.json"
        self.ensure_feedback_file()
    
    def ensure_feedback_file(self):
        if not self.feedback_file.exists():
            with open(self.feedback_file, 'w') as f:
                json.dump([], f)
    
    def save_feedback_locally(self, feedback_data: Dict) -> bool:
        try:
            with open(self.feedback_file, 'r') as f:
                existing_feedback = json.load(f)
            
            feedback_data['timestamp'] = datetime.datetime.now().isoformat()
            existing_feedback.append(feedback_data)
            
            with open(self.feedback_file, 'w') as f:
                json.dump(existing_feedback, f, indent=2)
            
            logger.info("Feedback saved locally")
            return True
        except Exception as e:
            logger.error(f"Error saving feedback locally: {e}")
            return False
    
    def send_feedback_email(self, feedback_data: Dict) -> bool:
        try:
            logger.info("Email sending disabled in demo mode - feedback saved locally")
            return True
        except Exception as e:
            logger.error(f"Error sending feedback email: {e}")
            return False
    
    def submit_feedback(self, feedback_type: str, message: str, user_email: str = "", rating: int = 0) -> Dict:
        feedback_data = {
            "type": feedback_type,
            "message": message,
            "user_email": user_email,
            "rating": rating,
            "user_agent": "Streamlit App",
            "app_version": "1.0"
        }
        
        local_success = self.save_feedback_locally(feedback_data)
        email_success = self.send_feedback_email(feedback_data)
        
        return {
            "success": local_success or email_success,
            "local_saved": local_success,
            "email_sent": email_success
        }

# ---------------- DATA LOADING FUNCTIONS ----------------
@st.cache_data(ttl=Config.CACHE_TTL)
def load_policies() -> List[Dict]:
    try:
        if not POLICIES_PATH.exists():
            logger.warning(f"Policies file not found at {POLICIES_PATH}")
            return []
        
        with open(POLICIES_PATH, "r", encoding='utf-8') as f:
            data = json.load(f)
        
        if not data:
            return []
        
        seen = set()
        cleaned_data = []
        for idx, p in enumerate(data[:Config.MAX_POLICIES]):
            if not isinstance(p, dict):
                continue
                
            pid = p.get("id", f"policy_{idx}")
            if pid in seen:
                bill_num = p.get("title", "").split(" ")[0].replace(".", "").lower()
                pid = f"{pid}_{bill_num}_{idx}"
            seen.add(pid)
            p["id"] = pid
            cleaned_data.append(p)
        
        logger.info(f"Loaded {len(cleaned_data)} policies")
        return cleaned_data
    
    except Exception as e:
        logger.error(f"Error loading policies: {e}")
        st.error(f"Error loading policies: {e}")
        return []

@st.cache_data(ttl=Config.CACHE_TTL)
def load_rules() -> Dict:
    try:
        if RULES_PATH.exists():
            with open(RULES_PATH, "r") as f:
                return yaml.safe_load(f) or {}
        return {}
    except Exception as e:
        logger.error(f"Error loading rules: {e}")
        return {}

@st.cache_data(ttl=Config.CACHE_TTL)
def load_company() -> Dict:
    try:
        if PROFILE_PATH.exists():
            with open(PROFILE_PATH, "r") as f:
                profile = json.load(f)
                profile.setdefault("code", "DEMO123")
                profile.setdefault("name", "DemoCo")
                profile.setdefault("naics", ["523150"])
                profile.setdefault("regions", ["US", "US-NY"])
                profile.setdefault("values", ["privacy", "worker_safety"])
                return profile
        return {"code": "DEMO123", "name": "DemoCo", "naics": ["523150"], "regions": ["US", "US-NY"], "values": ["privacy", "worker_safety"]}
    except Exception as e:
        logger.error(f"Error loading company profile: {e}")
        return {"code": "DEMO123", "name": "DemoCo", "naics": ["523150"], "regions": ["US", "US-NY"], "values": ["privacy", "worker_safety"]}

def save_company(profile: dict) -> bool:
    try:
        profile["last_saved"] = datetime.date.today().isoformat()
        with open(PROFILE_PATH, "w") as f:
            json.dump(profile, f, indent=2)
        logger.info("Company profile saved successfully")
        return True
    except Exception as e:
        logger.error(f"Error saving company profile: {e}")
        st.error(f"Error saving profile: {e}")
        return False

# ---------------- EMBEDDING FUNCTIONS ----------------
@st.cache_data(ttl=Config.CACHE_TTL, show_spinner=False)
def embed_text_cached(text: str) -> Optional[np.ndarray]:
    if not text or not text.strip():
        return None
    try:
        resp = client.embeddings.create(
            model=Config.EMBEDDING_MODEL,
            input=text[:8000]
        )
        emb = np.array(resp.data[0].embedding, dtype=np.float32)
        return emb
    except Exception as e:
        logger.warning(f"Embedding failed: {e}")
        return None

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    try:
        if a is None or b is None:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    except Exception:
        return 0.0

# ---------------- ENHANCED POLICY SCORER WITH NAICS SENSITIVITY ----------------
class PolicyScorer:
    def __init__(self):
        self.urgency_indicators = {
            "critical": ["immediate", "emergency", "urgent", "deadline", "expires"],
            "high": ["mandatory", "required", "shall", "must", "compliance"],
            "medium": ["should", "recommended", "encouraged", "preferred"],
            "low": ["may", "optional", "voluntary", "guidance"]
        }

    def get_primary_industry_from_naics(self, naics_codes: List[str]) -> Dict:
        """Determine primary industry from NAICS codes with enhanced mapping."""
        if not naics_codes:
            return {"code": "00", "name": "General", "keywords": [], "weight": 0.5}
        
        for naics in naics_codes:
            naics_prefix = naics[:2]
            
            # Handle special cases
            if naics_prefix in ["44", "45"]:
                return NAICS_INDUSTRY_MAPPING["44-45"]
            elif naics_prefix in ["31", "32", "33"]:
                return NAICS_INDUSTRY_MAPPING["31-33"]
            elif naics_prefix in NAICS_INDUSTRY_MAPPING:
                return NAICS_INDUSTRY_MAPPING[naics_prefix]
        
        # Default to general if no specific mapping
        return {"code": "00", "name": "General", "keywords": [], "weight": 0.5}

    def enhanced_score_policy(self, policy: Dict, company: Dict, embedding_similarity: float = 0.0) -> Dict:
        """Enhanced scoring with strong NAICS-based industry sensitivity."""
        try:
            text = (policy.get("title", "") + " " + policy.get("summary", "")).lower()
            jurisdiction = policy.get("jurisdiction", "").lower()
            stage = policy.get("stage", "").lower()

            # Get primary industry from NAICS
            primary_industry = self.get_primary_industry_from_naics(company.get("naics", []))
            
            # Calculate dimension scores with industry focus
            industry_score = self._calculate_industry_relevance(text, primary_industry)
            urgency_score = self._calculate_urgency(text, stage)
            impact_score = self._calculate_regulatory_impact(text, jurisdiction)
            values_score = self._calculate_values_alignment(text, company.get("values", []))
            geo_score = self._calculate_geographic_relevance(jurisdiction, company.get("regions", []))

            semantic_score = min(1.0, embedding_similarity * 2)

            # Weighted composite scores with strong industry weighting
            relevance = (
                industry_score * 0.35 +  # Increased industry weight
                values_score * 0.20 +
                semantic_score * 0.15 +  # Reduced semantic weight
                geo_score * 0.15 +
                urgency_score * 0.15
            )

            risk = (
                impact_score * 0.35 +
                urgency_score * 0.25 +
                industry_score * 0.25 +  # Increased industry risk weight
                geo_score * 0.15
            )

            confidence = self._calculate_confidence(policy, company, semantic_score, primary_industry)

            return {
                "relevance": round(min(1.0, relevance), 3),
                "risk": round(min(1.0, risk), 3),
                "confidence": round(confidence, 3),
                "dimensions": {
                    "industry_relevance": round(industry_score, 3),
                    "urgency": round(urgency_score, 3),
                    "regulatory_impact": round(impact_score, 3),
                    "values_alignment": round(values_score, 3),
                    "geographic_relevance": round(geo_score, 3),
                    "semantic_similarity": round(semantic_score, 3),
                    "primary_industry": primary_industry["name"]
                },
                "category": self._categorize_policy(text, primary_industry),
                "urgency_level": self._get_urgency_level(urgency_score),
                "risk_level": self._get_risk_level(risk)
            }
        except Exception as e:
            logger.error(f"Error scoring policy: {e}")
            return self._default_score()

    def _default_score(self) -> Dict:
        return {
            "relevance": 0.0,
            "risk": 0.0,
            "confidence": 0.0,
            "dimensions": {
                "industry_relevance": 0.0,
                "urgency": 0.0,
                "regulatory_impact": 0.0,
                "values_alignment": 0.0,
                "geographic_relevance": 0.0,
                "semantic_similarity": 0.0,
                "primary_industry": "Unknown"
            },
            "category": "Other",
            "urgency_level": "Low",
            "risk_level": "Low"
        }

    def _calculate_industry_relevance(self, text: str, primary_industry: Dict) -> float:
        """Calculate industry relevance with strong NAICS-based matching."""
        try:
            if not primary_industry or primary_industry["code"] == "00":
                return 0.3
                
            industry_keywords = primary_industry.get("keywords", [])
            industry_weight = primary_industry.get("weight", 0.7)
            
            # Count keyword matches
            matches = 0
            for keyword in industry_keywords:
                if keyword in text:
                    matches += 1
                    # Bonus for exact phrase matches
                    if f" {keyword} " in f" {text} ":
                        matches += 0.5
            
            # Calculate base score based on matches
            max_possible_matches = len(industry_keywords)
            base_score = min(1.0, matches / max(1, max_possible_matches * 0.3))  # Normalize
            
            # Apply industry-specific weight
            weighted_score = base_score * industry_weight
            
            # Bonus for title matches
            title_text = text.split('.')[0]  # First sentence often contains title
            title_matches = sum(1 for keyword in industry_keywords if keyword in title_text)
            if title_matches > 0:
                weighted_score = min(1.0, weighted_score + 0.2)
                
            return min(1.0, weighted_score)
        except Exception:
            return 0.3

    def _calculate_urgency(self, text: str, stage: str) -> float:
        try:
            urgency_score = 0.3
            for level, indicators in self.urgency_indicators.items():
                matches = sum(1 for indicator in indicators if indicator in text)
                if level == "critical":
                    urgency_score += matches * 0.3
                elif level == "high":
                    urgency_score += matches * 0.2
                elif level == "medium":
                    urgency_score += matches * 0.1
                    
            stage_multipliers = {
                "enacted": 0.4, "signed": 0.4, "passed": 0.3,
                "committee": 0.1, "introduced": 0.0
            }
            
            for stage_key, multiplier in stage_multipliers.items():
                if stage_key in stage:
                    urgency_score += multiplier
                    break
                    
            return min(1.0, urgency_score)
        except Exception:
            return 0.3

    def _calculate_regulatory_impact(self, text: str, jurisdiction: str) -> float:
        try:
            base_impact = 0.3
            high_impact_terms = ["penalty", "fine", "violation", "criminal", "enforcement", "ban", "prohibition"]
            medium_impact_terms = ["compliance", "reporting", "disclosure", "audit", "certification"]
            
            for term in high_impact_terms:
                if term in text:
                    base_impact += 0.15
            for term in medium_impact_terms:
                if term in text:
                    base_impact += 0.08
                    
            if "federal" in jurisdiction or "us-" not in jurisdiction.lower():
                base_impact *= 1.0
            elif "state" in jurisdiction:
                base_impact *= 0.8
            else:
                base_impact *= 0.6
                
            return min(1.0, base_impact)
        except Exception:
            return 0.3

    def _calculate_values_alignment(self, text: str, company_values: List[str]) -> float:
        try:
            value_keywords = {
                "privacy": ["privacy", "data protection", "personal information", "consent"],
                "sustainability": ["environment", "climate", "carbon", "renewable", "green"],
                "worker_safety": ["worker", "safety", "labor", "employee", "workplace"],
                "ai_ethics": ["artificial intelligence", "algorithm", "bias", "fairness", "transparency"]
            }
            
            if not company_values:
                return 0.3
                
            alignment_score = 0
            for value in company_values:
                if value in value_keywords:
                    keywords = value_keywords[value]
                    matches = sum(1 for keyword in keywords if keyword in text)
                    alignment_score += min(0.25, matches * 0.08)
                    
            return min(1.0, alignment_score)
        except Exception:
            return 0.3

    def _calculate_geographic_relevance(self, jurisdiction: str, company_regions: List[str]) -> float:
        try:
            if not company_regions:
                return 0.5
                
            jurisdiction_lower = jurisdiction.lower()
            for region in company_regions:
                region_lower = region.lower()
                if region_lower in jurisdiction_lower or jurisdiction_lower in region_lower:
                    return 1.0
                elif region_lower.startswith("us") and "federal" in jurisdiction_lower:
                    return 1.0
            return 0.2
        except Exception:
            return 0.5

    def _calculate_confidence(self, policy: Dict, company: Dict, semantic_score: float, primary_industry: Dict) -> float:
        try:
            confidence = 0.5
            text_length = len(policy.get("summary", ""))
            if text_length > 500:
                confidence += 0.2
            elif text_length > 200:
                confidence += 0.1
                
            confidence += semantic_score * 0.3
            
            # Boost confidence if we have strong industry alignment
            if primary_industry["code"] != "00":
                confidence += 0.2
                
            return min(1.0, confidence)
        except Exception:
            return 0.5

    def _categorize_policy(self, text: str, primary_industry: Dict) -> str:
        """Categorize policy with industry context."""
        categories = {
            "Privacy & Data": ["privacy", "data", "personal information", "gdpr"],
            "Labor & Employment": ["labor", "employment", "worker", "wage", "union"],
            "Technology & AI": ["artificial intelligence", "algorithm", "technology", "digital"],
            "Financial Services": ["financial", "banking", "cryptocurrency", "fintech"],
            "Environment & Climate": ["environment", "climate", "emission", "carbon"],
            "Healthcare": ["health", "medical", "patient", "healthcare"],
        }
        
        # Check if policy matches primary industry category first
        industry_name = primary_industry["name"].lower()
        for category, keywords in categories.items():
            if any(keyword in industry_name for keyword in category.lower().split()):
                # Check if policy content also matches
                if any(keyword in text for keyword in keywords):
                    return category
        
        # Fallback to content-based categorization
        for category, keywords in categories.items():
            if any(keyword in text for keyword in keywords):
                return category
        return "Other"

    def _get_urgency_level(self, score: float) -> str:
        if score >= 0.7: return "Critical"
        elif score >= 0.5: return "High"
        elif score >= 0.3: return "Medium"
        else: return "Low"

    def _get_risk_level(self, score: float) -> str:
        if score >= 0.7: return "High"
        elif score >= 0.4: return "Medium"
        else: return "Low"

# ---------------- SCORING FUNCTIONS ----------------
@st.cache_data(ttl=Config.CACHE_TTL)
def compute_enhanced_scores(_policies: List[Dict], _company: Dict, limit: int = 200) -> List[Tuple[Dict, Dict]]:
    """Compute enhanced scores for policies with progress tracking."""
    try:
        if not _policies or not _company:
            return []
            
        scorer = PolicyScorer()
        company_text = f"{_company['name']} {' '.join(_company.get('naics',[]))} {' '.join(_company.get('values',[]))} {' '.join(_company.get('regions',[]))}"
        emb_c = embed_text_cached(company_text)

        results = []
        policies_to_process = _policies[:limit]
        
        progress_text = "Scoring policies..."
        progress_bar = st.progress(0)
        
        for i, policy in enumerate(policies_to_process):
            text = (policy.get("title","") + " " + policy.get("summary","")).strip()
            emb_p = embed_text_cached(text)

            sim = 0.0
            if emb_p is not None and emb_c is not None:
                sim = cosine_similarity(emb_p, emb_c)

            score = scorer.enhanced_score_policy(policy, _company, sim)
            results.append((policy, score))
            
            progress_bar.progress((i + 1) / len(policies_to_process))
            
        progress_bar.empty()
        return results
        
    except Exception as e:
        logger.error(f"Error computing scores: {e}")
        st.error(f"Error computing scores: {e}")
        return []

# ---------------- ENHANCED GPT FUNCTIONS ----------------
def safe_gpt_call(prompt: str, max_retries: int = 2) -> str:
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=Config.GPT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                timeout=30
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"GPT call failed (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return "⚠️ AI analysis temporarily unavailable. Please try again later."
            time.sleep(1)

def gpt_summary(company: Dict, policy: Dict = None, score: Dict = None) -> str:
    """Generate GPT summary with industry context."""
    try:
        # Get primary industry info
        scorer = PolicyScorer()
        primary_industry = scorer.get_primary_industry_from_naics(company.get('naics', []))
        
        if policy and score:  # Detailed policy analysis
            prompt = f"""
            Company: {company['name']}
            Primary Industry: {primary_industry['name']}
            NAICS Codes: {', '.join(company.get('naics', []))}
            
            Policy: {policy['title']}
            Summary: {policy.get('summary','N/A')}
            Category: {score.get('category', 'Unknown')}
            Relevance: {score.get('relevance', 0)*100:.0f}%
            Risk: {score.get('risk', 0)*100:.0f}%
            Primary Industry Alignment: {score.get('dimensions', {}).get('primary_industry', 'Unknown')}

            Write 3–4 bullet points focusing on:
            - Why this policy matters specifically for a {primary_industry['name']} company
            - Key industry-specific risks & opportunities
            - Recommended actions based on the company's industry focus
            """
        else:  # High-level insights
            prompt = f"""
            Company: {company['name']}
            Primary Industry: {primary_industry['name']}
            NAICS: {', '.join(company.get('naics', []))}
            Regions: {', '.join(company.get('regions', []))}
            Values: {', '.join(company.get('values', []))}

            Write 4–5 bullets summarizing:
            - Key regulatory risks specific to {primary_industry['name']} industry
            - Emerging opportunities in the current regulatory landscape
            - Priority areas requiring immediate attention
            - Industry-specific compliance recommendations
            """
        return safe_gpt_call(prompt)
    except Exception as e:
        logger.error(f"Error in GPT summary: {e}")
        return "⚠️ AI analysis unavailable."

# ---------------- HELPER FUNCTIONS ----------------
def rule_based_recommendation(policy: Dict, company: Dict) -> List[str]:
    """Generate rule-based recommendations with industry context."""
    recs = []
    title = policy.get("title", "").lower()
    summary = policy.get("summary", "").lower()
    
    # Get primary industry
    scorer = PolicyScorer()
    primary_industry = scorer.get_primary_industry_from_naics(company.get('naics', []))

    # Industry-specific recommendations
    if primary_industry["code"] in ["51", "54"]:  # Tech
        if "privacy" in title or "privacy" in summary:
            recs.append("Review data handling practices and update privacy policies for compliance.")
        if "ai" in title or "artificial intelligence" in summary:
            recs.append("Establish AI ethics review board and develop compliance framework.")
        if "cybersecurity" in title or "data breach" in summary:
            recs.append("Conduct security audit and implement enhanced protection measures.")
    
    elif primary_industry["code"] == "52":  # Finance
        if "financial" in title or "banking" in summary:
            recs.append("Review financial compliance controls and update risk management protocols.")
        if "crypto" in title or "blockchain" in summary:
            recs.append("Evaluate digital asset compliance and update anti-money laundering procedures.")
        if "payment" in title or "transaction" in summary:
            recs.append("Audit payment systems and ensure regulatory compliance.")
    
    elif primary_industry["code"] == "62":  # Healthcare
        if "health" in title or "medical" in summary:
            recs.append("Review HIPAA compliance and patient data handling procedures.")
        if "telemedicine" in title or "remote care" in summary:
            recs.append("Update telemedicine protocols and ensure cross-state compliance.")
    
    # General recommendations
    if not recs:
        recs.append("Monitor this bill for developments and assess applicability to your operations.")
    
    recs.append(f"Consult with {primary_industry['name']} industry experts for specialized guidance.")
    
    return recs

def validate_company_profile(profile: Dict) -> bool:
    required = ["name", "naics", "regions"]
    missing = [field for field in required if not profile.get(field)]
    if missing:
        st.error(f"Missing required fields: {', '.join(missing)}")
        return False
    return True

def clear_all_caches():
    """Clear all caches to force recomputation when company profile changes."""
    if "scored_policies" in st.session_state:
        del st.session_state["scored_policies"]
    if "dashboard_summary" in st.session_state:
        del st.session_state["dashboard_summary"]
    # Clear any policy-specific GPT analyses
    for key in list(st.session_state.keys()):
        if key.startswith("gpt_analysis_"):
            del st.session_state[key]
    st.cache_data.clear()

# ---------------- FEEDBACK PAGE ----------------
def page_feedback():
    st.title("💬 Feedback & Suggestions")
    st.markdown("We'd love to hear your thoughts to improve the Regulatory Risk Scorer!")
    
    feedback_system = FeedbackSystem()
    
    with st.container():
        st.markdown('<div class="feedback-section">', unsafe_allow_html=True)
        
        with st.form("feedback_form"):
            st.subheader("Share Your Feedback")
            
            feedback_type = st.selectbox(
                "Type of feedback",
                ["General Feedback", "Bug Report", "Feature Request", "UI/UX Suggestion", "Data Issue"]
            )
            
            rating = st.slider("Overall satisfaction (optional)", 1, 5, 4)
            st.caption("1 = Very dissatisfied, 5 = Very satisfied")
            
            user_email = st.text_input("Email (optional - if you'd like a response)")
            
            message = st.text_area(
                "Your feedback*",
                placeholder="Please share your thoughts, suggestions, or report any issues you've encountered...",
                height=150
            )
            
            submitted = st.form_submit_button("Submit Feedback", type="primary")
            
            if submitted:
                if not message.strip():
                    st.error("Please enter your feedback message")
                else:
                    with st.spinner("Submitting your feedback..."):
                        result = feedback_system.submit_feedback(
                            feedback_type=feedback_type,
                            message=message,
                            user_email=user_email,
                            rating=rating
                        )
                        
                        if result["success"]:
                            st.markdown(
                                f'<div class="feedback-success">'
                                f'✅ Thank you for your feedback! Your input has been received and will help us improve the application.'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f'<div class="feedback-error">'
                                f'❌ Sorry, there was an issue submitting your feedback. Please try again later.'
                                f'</div>',
                                unsafe_allow_html=True
                            )
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("What kind of feedback is helpful?")
        st.markdown("""
        - **Bug reports**: Something not working as expected
        - **Feature requests**: New functionality you'd like to see
        - **UI/UX suggestions**: Improvements to the interface
        - **Data accuracy**: Issues with policy scoring or categorization
        - **Performance**: Speed or loading time concerns
        """)
    
    with col2:
        st.subheader("Response time")
        st.markdown("""
        We review all feedback regularly:
        - **Bug reports**: Typically addressed within 1-2 business days
        - **Feature requests**: Considered in our monthly planning
        - **Other feedback**: Reviewed during our weekly team meetings
        """)

# ---------------- UI PAGES ----------------
def page_landing():
    st.title("👋 Welcome to Regulatory Risk Scorer")
    st.subheader("Assess risks & opportunities from U.S. policies")
    st.markdown("---")
    
    if st.button("➡ Continue to Onboarding", key="landing_btn", type="primary"):
        st.session_state["page"] = "onboard"
        st.rerun()

def page_onboard():
    st.title("🏢 Onboard Your Company")
    
    with st.form("onboard_form", clear_on_submit=False):
        code = st.text_input("Company code", st.session_state.company.get("code", ""))
        name = st.text_input("Company name*", st.session_state.company.get("name", ""))
        naics = st.text_input("NAICS (comma-separated)*", ", ".join(st.session_state.company.get("naics", [])))
        regions = st.text_input("Regions (comma-separated)*", ", ".join(st.session_state.company.get("regions", [])))
        values = st.multiselect("Values", options=list(VALUE_LABELS.keys()), 
                               format_func=lambda v: VALUE_LABELS[v], 
                               default=st.session_state.company.get("values", []))
        
        if st.form_submit_button("Save & Continue →", type="primary"):
            if not name or not naics or not regions:
                st.error("Please fill in all required fields (*)")
            else:
                updated_profile = {
                    "code": code or "DEMO123",
                    "name": name.strip(),
                    "naics": [x.strip() for x in naics.split(",") if x.strip()],
                    "regions": [x.strip() for x in regions.split(",") if x.strip()],
                    "values": values
                }
                
                if save_company(updated_profile):
                    st.session_state.company = updated_profile
                    # Clear all caches to force recomputation
                    clear_all_caches()
                    st.session_state["page"] = "insights"
                    st.rerun()

    st.markdown("""
        <div class="demo-box">
        <b>💡 Demo Examples:</b><br>
        • <b>Tech Company</b>: Code: TECH01, NAICS: 511210, Regions: US, US-CA<br>
        • <b>Finance Company</b>: Code: FINANCE01, NAICS: 522110, Regions: US, US-NY<br>
        • <b>Healthcare Company</b>: Code: HEALTH01, NAICS: 621111, Regions: US, US-TX<br>
        </div>
    """, unsafe_allow_html=True)

def page_insights():
    st.title("📊 Executive Dashboard")

    if not st.session_state.company or not st.session_state.company.get("name"):
        st.error("⚠️ Please complete company onboarding first.")
        if st.button("Go to Onboarding"):
            st.session_state.page = "onboard"
            st.rerun()
        return

    # Display current industry context
    scorer = PolicyScorer()
    primary_industry = scorer.get_primary_industry_from_naics(st.session_state.company.get('naics', []))
    st.info(f"**Industry Context**: Analyzing policies for {primary_industry['name']} company")

    # GPT Executive Summary
    st.subheader("🤖 Executive Summary")
    summary_key = "dashboard_summary"
    
    if summary_key not in st.session_state:
        if st.button("Generate Executive Summary with GPT", key="dashboard_summary_btn"):
            with st.spinner("Generating industry-specific executive summary..."):
                st.session_state[summary_key] = gpt_summary(st.session_state.company)
            st.rerun()
    
    if summary_key in st.session_state:
        st.markdown(st.session_state[summary_key])

    st.markdown("---")

    # Enhanced Dashboard Visuals
    if "scored_policies" not in st.session_state or st.session_state.scored_policies is None:
        with st.spinner("⚡ Scoring policies with industry-specific analysis..."):
            st.session_state.scored_policies = compute_enhanced_scores(
                st.session_state.policies, st.session_state.company, limit=150
            )

    scored_policies = st.session_state.scored_policies
    if not scored_policies:
        st.error("No policies found or scoring failed. Check your data files.")
        return

    # Prepare data for visualization
    df_data = []
    for policy, score in scored_policies:
        df_data.append({
            'title': policy.get('title', ''),
            'relevance': score['relevance'],
            'risk': score['risk'],
            'confidence': score['confidence'],
            'category': score['category'],
            'urgency_level': score['urgency_level'],
            'risk_level': score['risk_level'],
            'jurisdiction': policy.get('jurisdiction', ''),
            'stage': policy.get('stage', ''),
            'policy_id': policy.get('id', ''),
            'primary_industry': score.get('dimensions', {}).get('primary_industry', 'Unknown'),
            **score['dimensions']
        })
    
    df = pd.DataFrame(df_data)

    # Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1: 
        st.metric("Total Policies", len(df))
    with col2: 
        st.metric("High Risk Policies", len(df[df['risk'] > 0.7]))
    with col3: 
        st.metric("Industry Relevance", f"{df['industry_relevance'].mean()*100:.0f}%")
    with col4: 
        st.metric("Avg Confidence", f"{df['confidence'].mean()*100:.0f}%")

    st.markdown("---")

    # Risk vs Relevance Scatter Plot
    st.subheader("📈 Risk vs Relevance (Industry Focus)")
    if len(df) > 0:
        fig_scatter = px.scatter(
            df, x='relevance', y='risk',
            size='industry_relevance', color='category',
            hover_data=['title', 'urgency_level', 'primary_industry'],
            title=f"Policy Risk vs Relevance - {primary_industry['name']} Focus"
        )
        fig_scatter.add_hline(y=0.5, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scatter.add_vline(x=0.5, line_dash="dash", line_color="gray", opacity=0.5)
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("No data available for visualization.")

    # Policy Categories
    st.subheader("📊 Policy Categories by Industry Relevance")
    if len(df) > 0:
        category_industry = df.groupby('category')['industry_relevance'].mean().sort_values(ascending=False)
        fig_bar = px.bar(x=category_industry.index, y=category_industry.values,
                        title="Average Industry Relevance by Policy Category")
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No category data available.")

    # Top Priority Policies - FIXED VIEW DETAILS BUTTONS
    st.subheader("🚨 Top Priority Policies for Your Industry")
    if len(df) > 0:
        # Prioritize policies with high industry relevance
        df['priority_score'] = (df['relevance'] * 0.3 + df['risk'] * 0.3 + df['industry_relevance'] * 0.4)
        top_policies = df.nlargest(5, 'priority_score')

        for idx, row in top_policies.iterrows():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"**{row['title']}**")
                st.write(f"**Industry Fit**: {row['industry_relevance']:.0%} • "
                       f"Risk: {row['risk_level']} • "
                       f"Relevance: {row['relevance']:.0%}")
                st.write(f"*Primary Industry: {row['primary_industry']}*")
            with col2:
                # FIXED: Use a unique key and proper session state assignment
                if st.button("View Details", key=f"view_insights_{row['policy_id']}"):
                    st.session_state.selected_policy_id = row['policy_id']
                    st.session_state.page = "detail"
                    st.rerun()
            st.divider()
    else:
        st.info("No priority policies to display.")

    # Navigation
    st.markdown("---")
    if st.button("📑 View All Policies"):
        st.session_state.page = "policies"
        st.rerun()

def page_policies():
    st.title("📑 Relevant Policies")
    st.caption("Sorted, searchable, and filterable with industry context")

    if "scored_policies" not in st.session_state or st.session_state.scored_policies is None:
        st.info("Please visit the Insights page first to score policies.")
        if st.button("Go to Insights"):
            st.session_state.page = "insights"
            st.rerun()
        return

    scored_policies = st.session_state.scored_policies
    if not scored_policies:
        st.error("No scored policies available.")
        return

    # Get industry context
    scorer = PolicyScorer()
    primary_industry = scorer.get_primary_industry_from_naics(st.session_state.company.get('naics', []))
    st.info(f"**Viewing policies filtered for**: {primary_industry['name']}")

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        search_query = st.text_input("🔍 Search policies", placeholder="Title, summary, industry terms...")
    with col2:
        risk_filter = st.selectbox("Risk Level", ["All", "High", "Medium", "Low"])
    with col3:
        sort_option = st.selectbox("Sort by", ["Industry Relevance", "Relevance", "Risk", "Alphabetical"])

    # Apply filters
    filtered_policies = []
    for policy, score in scored_policies:
        if search_query:
            search_text = f"{policy.get('title', '')} {policy.get('summary', '')}".lower()
            if search_query.lower() not in search_text:
                continue
        
        if risk_filter != "All" and score.get('risk_level', '').lower() != risk_filter.lower():
            continue
            
        filtered_policies.append((policy, score))

    # Apply sorting
    if sort_option == "Industry Relevance":
        filtered_policies.sort(key=lambda x: x[1]["dimensions"]["industry_relevance"], reverse=True)
    elif sort_option == "Relevance":
        filtered_policies.sort(key=lambda x: x[1]["relevance"], reverse=True)
    elif sort_option == "Risk":
        filtered_policies.sort(key=lambda x: x[1]["risk"], reverse=True)
    elif sort_option == "Alphabetical":
        filtered_policies.sort(key=lambda x: x[0]["title"].lower())

    # Pagination
    page_size = 10
    total_pages = max(1, (len(filtered_policies) + page_size - 1) // page_size)
    current_page = st.session_state.get("policy_page", 1)
    
    if current_page > total_pages:
        current_page = 1
        st.session_state.policy_page = 1

    start_idx = (current_page - 1) * page_size
    end_idx = min(start_idx + page_size, len(filtered_policies))
    page_policies = filtered_policies[start_idx:end_idx]

    # Display policies - FIXED VIEW DETAILS BUTTONS
    if not page_policies:
        st.info("No policies match your filters.")
    else:
        for i, (policy, score) in enumerate(page_policies):
            with st.container():
                col1, col2, col3, col4 = st.columns([5, 2, 2, 2])
                with col1:
                    st.subheader(policy.get("title", "Untitled Policy"))
                    st.caption(f"{policy.get('jurisdiction', 'Unknown')} • {policy.get('stage', 'Unknown')}")
                    st.caption(f"**Industry Alignment**: {score['dimensions']['industry_relevance']:.0%} • "
                             f"Category: {score['category']}")
                with col2: 
                    st.metric("Relevance", f"{score['relevance']*100:.0f}%")
                with col3: 
                    risk_color = "risk-high" if score['risk'] > 0.7 else "risk-medium" if score['risk'] > 0.4 else "risk-low"
                    st.markdown(f"<div class='{risk_color}'>Risk: {score['risk']*100:.0f}%</div>", unsafe_allow_html=True)
                with col4:
                    # FIXED: Use a unique key and proper session state assignment
                    if st.button("View Details", key=f"view_policies_{policy['id']}"):
                        st.session_state.selected_policy_id = policy["id"]
                        st.session_state.page = "detail"
                        st.rerun()
                st.divider()

    # Pagination controls
    if total_pages > 1:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            if st.button("⬅ Previous", key="prev_btn") and current_page > 1:
                st.session_state.policy_page = current_page - 1
                st.rerun()
        with col2:
            st.write(f"Page {current_page} of {total_pages}")
        with col3:
            if st.button("Next ➡", key="next_btn") and current_page < total_pages:
                st.session_state.policy_page = current_page + 1
                st.rerun()

    # Navigation
    st.markdown("---")
    if st.button("📊 Back to Dashboard"):
        st.session_state.page = "insights"
        st.rerun()

def page_policy_detail():
    st.title("📋 Policy Details")
    
    selected_id = st.session_state.get("selected_policy_id")
    if not selected_id:
        st.error("No policy selected.")
        if st.button("Back to Policies"):
            st.session_state["page"] = "policies"
            st.rerun()
        return

    # Find the selected policy
    scored_policies = st.session_state.get("scored_policies", [])
    policy_match = None
    score_match = None
    
    for policy, score in scored_policies:
        if policy.get("id") == selected_id:
            policy_match = policy
            score_match = score
            break

    if not policy_match or not score_match:
        st.error("Policy not found.")
        if st.button("Back to Policies"):
            st.session_state["page"] = "policies"
            st.rerun()
        return

    # Display industry context
    scorer = PolicyScorer()
    primary_industry = scorer.get_primary_industry_from_naics(st.session_state.company.get('naics', []))
    st.info(f"**Industry Context**: {primary_industry['name']} • "
           f"Industry Alignment: {score_match['dimensions']['industry_relevance']:.0%}")

    # Policy header
    st.markdown(f"## {policy_match.get('title', 'Untitled Policy')}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Jurisdiction:** {policy_match.get('jurisdiction', 'Unknown')}")
        st.write(f"**Stage:** {policy_match.get('stage', 'Unknown')}")
    with col2:
        st.write(f"**Category:** {score_match.get('category', 'Unknown')}")
        st.write(f"**Urgency:** {score_match.get('urgency_level', 'Unknown')}")

    # Summary section
    st.subheader("📄 Summary")
    st.write(policy_match.get("summary", "No summary available."))
    
    if policy_match.get("source_url"):
        st.markdown(f"[🔗 View full text]({policy_match['source_url']})")

    # Scores section
    st.subheader("📊 Scores")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Relevance", f"{score_match['relevance']*100:.0f}%")
    with col2:
        risk_color = "risk-high" if score_match['risk'] > 0.7 else "risk-medium" if score_match['risk'] > 0.4 else "risk-low"
        st.markdown(f"<div class='{risk_color}'>Risk: {score_match['risk']*100:.0f}%</div>", unsafe_allow_html=True)
    with col3:
        st.metric("Industry Fit", f"{score_match['dimensions']['industry_relevance']*100:.0f}%")
    with col4:
        st.metric("Confidence", f"{score_match['confidence']*100:.0f}%")

    # GPT Analysis
    st.subheader("🤖 AI Analysis")
    policy_key = f"gpt_analysis_{selected_id}"
    
    if policy_key not in st.session_state:
        if st.button("Generate AI Analysis", key="gpt_analyze_btn"):
            with st.spinner("Generating industry-specific AI analysis..."):
                st.session_state[policy_key] = gpt_summary(st.session_state.company, policy_match, score_match)
            st.rerun()
    
    if policy_key in st.session_state:
        st.markdown(st.session_state[policy_key])

    # Recommendations
    st.subheader("✅ Industry-Specific Recommended Actions")
    recommendations = rule_based_recommendation(policy_match, st.session_state.company)
    for rec in recommendations:
        st.write(f"• {rec}")

    # Back button - FIXED: Proper navigation back to policies page
    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅ Back to Policies", key="back_to_policies"):
            st.session_state["page"] = "policies"
            st.rerun()
    with col2:
        if st.button("📊 Back to Dashboard", key="back_to_dashboard"):
            st.session_state["page"] = "insights"
            st.rerun()

# ---------------- MAIN APPLICATION ----------------
def main():
    # Initialize session state
    required_session_vars = {
        "page": "landing",
        "selected_policy_id": None,
        "policy_page": 1,
        "company": load_company(),
        "policies": load_policies(),
        "rules": load_rules(),
        "scored_policies": None
    }
    
    for var, default_value in required_session_vars.items():
        if var not in st.session_state:
            st.session_state[var] = default_value

    # Sidebar navigation
    with st.sidebar:
        st.title("🧭 Navigation")
        
        # Display current industry context
        if st.session_state.company and st.session_state.company.get("naics"):
            scorer = PolicyScorer()
            primary_industry = scorer.get_primary_industry_from_naics(st.session_state.company.get('naics', []))
            st.write(f"**Industry:** {primary_industry['name']}")
        
        st.write(f"**Current Page:** {st.session_state.page.title()}")
        
        st.markdown("---")
        st.subheader("Go to:")
        
        page_buttons = [
            ("🏠 Landing", "landing"),
            ("🏢 Onboard", "onboard"), 
            ("📊 Insights", "insights"),
            ("📑 Policies", "policies"),
            ("💬 Feedback", "feedback")
        ]
        
        for page_name, page_value in page_buttons:
            if st.button(page_name, key=f"nav_{page_value}", use_container_width=True):
                if st.session_state.page != page_value:
                    st.session_state.page = page_value
                    st.rerun()
        
        st.markdown("---")
        st.caption(f"Company: {st.session_state.company.get('name', 'Not set')}")
        st.caption(f"Policies loaded: {len(st.session_state.policies)}")

    # PAGE ROUTER
    try:
        if st.session_state.page == "landing":
            page_landing()
        elif st.session_state.page == "onboard":
            page_onboard()
        elif st.session_state.page == "insights":
            page_insights()
        elif st.session_state.page == "policies":
            page_policies()
        elif st.session_state.page == "detail":
            page_policy_detail()
        elif st.session_state.page == "feedback":
            page_feedback()
        else:
            st.session_state.page = "landing"
            st.rerun()
    except Exception as e:
        st.error(f"Error loading page: {e}")
        st.session_state.page = "landing"
        st.rerun()

if __name__ == "__main__":
    main()
