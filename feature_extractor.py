"""
feature_extractor.py
Extracts phishing-detection features from a raw URL.
No manual input required — just pass a URL string.
"""

import re
import math
import socket
import urllib.parse as urlparse
from datetime import datetime

import tldextract
import ipaddress

# ── optional heavy deps (graceful fallback) ────────────────────────────────
try:
    import whois as python_whois
    WHOIS_AVAILABLE = True
except ImportError:
    WHOIS_AVAILABLE = False

# ── constants ──────────────────────────────────────────────────────────────
SHORTENING_SERVICES = re.compile(
    r"bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im"
    r"|is\.gd|cli\.gs|yfrog\.com|migre\.me|ff\.im|tiny\.cc|url4\.eu|twit\.ac"
    r"|su\.pr|twurl\.nl|snipurl\.com|short\.to|budurl\.com|ping\.fm|post\.ly"
    r"|just\.as|bkite\.com|snipr\.com|fic\.kr|loopt\.us|doiop\.com|tweetr\.org",
    re.IGNORECASE,
)

SUSPICIOUS_WORDS = [
    "secure", "account", "update", "banking", "login", "signin", "verify",
    "confirm", "password", "credential", "paypal", "ebay", "amazon", "apple",
    "microsoft", "google", "support", "alert", "urgent", "suspended", "free",
    "prize", "winner", "click", "here", "limited", "offer",
]

IP_PATTERN = re.compile(
    r"(([01]?\d\d?|2[0-4]\d|25[0-5])\.){3}([01]?\d\d?|2[0-4]\d|25[0-5])"
)


# ── helpers ────────────────────────────────────────────────────────────────

def _entropy(text: str) -> float:
    """Shannon entropy of a string."""
    if not text:
        return 0.0
    probs = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def _is_ip(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _resolve_ip(hostname: str) -> str:
    try:
        return socket.gethostbyname(hostname)
    except Exception:
        return ""


def _whois_domain_age_days(domain: str) -> int:
    """Return domain age in days, -1 if unavailable."""
    if not WHOIS_AVAILABLE:
        return -1
    try:
        w = python_whois.whois(domain)
        creation = w.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if creation:
            return (datetime.now() - creation).days
    except Exception:
        pass
    return -1


# ── main extractor ─────────────────────────────────────────────────────────

def extract_features(url: str) -> dict:
    """
    Extract a fixed set of lexical + host-based features from a URL.
    Returns a flat dict; keys match FEATURE_NAMES below.
    """
    # ── parse ──────────────────────────────────────────────────────────────
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed   = urlparse.urlparse(url)
    ext      = tldextract.extract(url)
    hostname = parsed.hostname or ""
    path     = parsed.path or ""
    query    = parsed.query or ""
    fragment = parsed.fragment or ""
    full     = url

    domain       = ext.domain
    suffix       = ext.suffix
    subdomain    = ext.subdomain
    registered   = f"{domain}.{suffix}" if suffix else domain

    # ── lexical URL features ───────────────────────────────────────────────
    f = {}

    f["url_length"]              = len(full)
    f["hostname_length"]         = len(hostname)
    f["path_length"]             = len(path)
    f["query_length"]            = len(query)
    f["fragment_length"]         = len(fragment)

    f["num_dots"]                = full.count(".")
    f["num_hyphens"]             = full.count("-")
    f["num_underscores"]         = full.count("_")
    f["num_slashes"]             = full.count("/")
    f["num_at"]                  = full.count("@")
    f["num_question"]            = full.count("?")
    f["num_ampersand"]           = full.count("&")
    f["num_equals"]              = full.count("=")
    f["num_percent"]             = full.count("%")
    f["num_digits"]              = sum(c.isdigit() for c in full)
    f["num_letters"]             = sum(c.isalpha() for c in full)
    f["digit_ratio"]             = f["num_digits"] / max(len(full), 1)
    f["letter_ratio"]            = f["num_letters"] / max(len(full), 1)

    f["url_entropy"]             = _entropy(full)
    f["hostname_entropy"]        = _entropy(hostname)
    f["path_entropy"]            = _entropy(path)

    # ── structural flags ───────────────────────────────────────────────────
    f["has_ip"]                  = int(_is_ip(hostname))
    f["is_https"]                = int(parsed.scheme == "https")
    f["has_at"]                  = int("@" in full)
    f["has_double_slash"]        = int("//" in path)
    f["has_dash_in_domain"]      = int("-" in (domain + subdomain))
    f["has_port"]                = int(parsed.port is not None and parsed.port not in (80, 443))
    f["is_shortened"]            = int(bool(SHORTENING_SERVICES.search(hostname)))
    f["prefix_suffix"]           = int("-" in registered)

    # ── subdomain features ─────────────────────────────────────────────────
    sub_parts = subdomain.split(".") if subdomain else []
    f["subdomain_count"]         = len(sub_parts)
    f["subdomain_length"]        = len(subdomain)
    f["has_www"]                 = int(subdomain.lower().startswith("www"))
    f["subdomain_entropy"]       = _entropy(subdomain)

    # ── domain features ────────────────────────────────────────────────────
    f["domain_length"]           = len(domain)
    f["tld_length"]              = len(suffix)
    f["num_subdomains"]          = subdomain.count(".") + 1 if subdomain else 0

    # multi-part TLD (e.g. co.uk)
    f["tld_parts"]               = suffix.count(".") + 1 if suffix else 0

    # digit ratio in domain
    f["domain_digit_ratio"]      = sum(c.isdigit() for c in domain) / max(len(domain), 1)

    # ── path features ──────────────────────────────────────────────────────
    f["path_depth"]              = path.rstrip("/").count("/")
    f["num_path_params"]         = len(query.split("&")) if query else 0
    f["has_exe"]                 = int(bool(re.search(r"\.(exe|zip|rar|dmg|apk|bat|sh)$", path, re.I)))
    f["has_php"]                 = int(".php" in path.lower())
    f["has_html"]                = int(bool(re.search(r"\.(html?|asp|aspx|jsp)$", path, re.I)))

    # ── suspicious content ─────────────────────────────────────────────────
    url_lower = full.lower()
    f["suspicious_word_count"]   = sum(w in url_lower for w in SUSPICIOUS_WORDS)
    f["has_login"]               = int("login" in url_lower or "signin" in url_lower)
    f["has_secure"]              = int("secure" in url_lower)
    f["has_update"]              = int("update" in url_lower or "verify" in url_lower)
    f["has_free"]                = int("free" in url_lower)
    f["brand_in_subdomain"]      = int(any(b in subdomain.lower() for b in [
                                        "paypal","amazon","ebay","google","apple","microsoft","banking"]))
    f["brand_in_path"]           = int(any(b in path.lower() for b in [
                                        "paypal","amazon","ebay","google","apple","microsoft","banking"]))

    # ── encoding / obfuscation ─────────────────────────────────────────────
    f["num_encoded_chars"]       = len(re.findall(r"%[0-9a-fA-F]{2}", full))
    f["has_hex"]                 = int(bool(re.search(r"0x[0-9a-fA-F]+", full)))
    f["num_special_chars"]       = sum(c in "!#$&'*+,;=~`|^{}[]<>" for c in full)

    # ── length-based ratios ────────────────────────────────────────────────
    f["path_url_ratio"]          = len(path) / max(len(full), 1)
    f["query_url_ratio"]         = len(query) / max(len(full), 1)
    f["hostname_url_ratio"]      = len(hostname) / max(len(full), 1)

    # ── TLD suspicion (common vs rare) ─────────────────────────────────────
    RARE_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "pw", "club",
                 "work", "party", "gdn", "stream", "download", "racing"}
    f["rare_tld"]                = int(suffix.lower().split(".")[-1] in RARE_TLDS)

    # ── WHOIS / DNS (slow — cached per session) ────────────────────────────
    f["domain_age_days"]         = _whois_domain_age_days(registered)

    # Resolve to IP for extra features
    resolved_ip = _resolve_ip(hostname)
    f["resolves"]                = int(bool(resolved_ip))

    # ── derived aggregate features ─────────────────────────────────────────
    f["total_special"]           = (f["num_dots"] + f["num_hyphens"] +
                                    f["num_at"] + f["num_percent"] +
                                    f["num_question"] + f["num_ampersand"])
    f["obfuscation_score"]       = (f["num_encoded_chars"] * 2 +
                                    f["has_hex"] * 3 +
                                    f["has_ip"] * 5 +
                                    f["is_shortened"] * 4)

    return f


# ── canonical feature list (training must use same order) ─────────────────

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "query_length",
    "fragment_length", "num_dots", "num_hyphens", "num_underscores",
    "num_slashes", "num_at", "num_question", "num_ampersand", "num_equals",
    "num_percent", "num_digits", "num_letters", "digit_ratio", "letter_ratio",
    "url_entropy", "hostname_entropy", "path_entropy",
    "has_ip", "is_https", "has_at", "has_double_slash", "has_dash_in_domain",
    "has_port", "is_shortened", "prefix_suffix",
    "subdomain_count", "subdomain_length", "has_www", "subdomain_entropy",
    "domain_length", "tld_length", "num_subdomains", "tld_parts",
    "domain_digit_ratio",
    "path_depth", "num_path_params", "has_exe", "has_php", "has_html",
    "suspicious_word_count", "has_login", "has_secure", "has_update", "has_free",
    "brand_in_subdomain", "brand_in_path",
    "num_encoded_chars", "has_hex", "num_special_chars",
    "path_url_ratio", "query_url_ratio", "hostname_url_ratio",
    "rare_tld",
    "domain_age_days", "resolves",
    "total_special", "obfuscation_score",
]


def features_to_vector(url: str) -> list:
    """Return a list of feature values in FEATURE_NAMES order."""
    d = extract_features(url)
    return [d[k] for k in FEATURE_NAMES]
