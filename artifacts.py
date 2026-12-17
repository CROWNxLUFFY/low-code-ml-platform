"""Authenticated model artifacts. Never deserialize unauthenticated model input."""
import gzip
import hmac
import os
import secrets
import sklearn
import skops.io as sio
from data import InputError

MAGIC = b"MLSTUDIO1\x00"
MAX_ARTIFACT = 1_400_000
# These types are only allowed after validating a server-issued HMAC.
ALLOWED_TYPES = {"numpy.dtype", "sklearn.tree._tree.Tree"}
LOCAL_KEY = secrets.token_bytes(32)


def signing_key():
    value = os.environ.get("MODEL_SIGNING_KEY")
    if value and len(value) >= 32:
        return value.encode()
    if os.environ.get("VERCEL") or os.environ.get("ML_REQUIRE_SIGNING_KEY") or value:
        return None
    return LOCAL_KEY


def pack(bundle):
    key = signing_key()
    if not key:
        raise InputError("Model download is disabled until the host configures MODEL_SIGNING_KEY (32+ characters).")
    data = sio.dumps({"version": sklearn.__version__, **bundle})
    unknown = set(sio.get_untrusted_types(data=data))
    if unknown - ALLOWED_TYPES:
        raise InputError("This pipeline contains an unsupported serialization type; training results are still available.")
    body = gzip.compress(data, compresslevel=6)
    result = MAGIC + hmac.digest(key, MAGIC + body, "sha256") + body
    if len(result) > MAX_ARTIFACT:
        raise InputError("Model exceeds the 1.4 MB portable artifact limit; try a smaller dataset or simpler model.")
    return result


def unpack(raw):
    key = signing_key()
    if not key:
        raise InputError("Model prediction is disabled until MODEL_SIGNING_KEY is configured.")
    if len(raw) > MAX_ARTIFACT or len(raw) <= len(MAGIC) + 32 or not raw.startswith(MAGIC):
        raise InputError("Upload a valid .mlmodel file exported by this ML Studio instance. Pickle is not supported.")
    sig = raw[len(MAGIC):len(MAGIC)+32]
    body = raw[len(MAGIC)+32:]
    if not hmac.compare_digest(sig, hmac.digest(key, MAGIC + body, "sha256")):
        raise InputError("Model signature is invalid. Use a model exported by this deployment with its current signing key.")
    try:
        data = gzip.decompress(body)
        unknown = set(sio.get_untrusted_types(data=data))
        if unknown - ALLOWED_TYPES:
            raise InputError("Model contains unsupported types.")
        bundle = sio.loads(data, trusted=list(ALLOWED_TYPES))
        if bundle["version"] != sklearn.__version__:
            raise InputError("Model was exported using another scikit-learn version. Retrain it here.")
        return bundle
    except InputError:
        raise
    except Exception as exc:
        raise InputError("This model cannot be loaded. Retrain it with the current application.") from exc
