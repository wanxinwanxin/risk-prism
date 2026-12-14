"""HTTP API for the risk model, plus the rendered explorer site.

Run with `riskprism-api` (or `uvicorn riskprism.api_server:app`). Serves:
    /api/v1/*      JSON risk endpoints (same surface as the MCP server)
    /api/docs      interactive OpenAPI docs
    /mcp           hosted MCP endpoint (streamable HTTP, stateless) — the
                   same seven tools as the local `riskprism-mcp` server,
                   with no install and no artifact download
    /              the rendered explorer site ($RISKPRISM_SITE, default ./site)

Artifacts load from $RISKPRISM_ARTIFACTS (default ./artifacts). If meta.json
is absent there, the latest release tarball is downloaded at boot from
$RISKPRISM_ARTIFACTS_URL, so a deployed image always serves the newest
published build without rebuilding. All volatilities are annualized decimals.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import BaseModel, Field

from riskprism import mcp_server as _agent_tools
from riskprism.risk import RiskModel

DEFAULT_ARTIFACTS_URL = (
    "https://github.com/wanxinwanxin/risk-prism/releases/latest/download/"
    "riskprism-artifacts.tar.gz"
)
DEFAULT_ARTIFACTS_SH_URL = (
    "https://github.com/wanxinwanxin/risk-prism/releases/latest/download/"
    "riskprism-artifacts-sh.tar.gz"
)


def _ensure_artifacts(path: Path, url: str | None = None,
                      horizon: str = "medium") -> None:
    """Download and unpack the latest release tarball if `path` is empty.

    The fixed `releases/latest` URL breaks whenever the repository's
    newest release is a package release (`v*` tag, no artifact assets),
    so any failure falls back to the registry, which resolves the newest
    `model-*` build that carries this horizon's artifacts.
    """
    if (path / "meta.json").exists():
        return
    import tarfile

    import requests

    from riskprism import registry

    url = url or os.environ.get("RISKPRISM_ARTIFACTS_URL", DEFAULT_ARTIFACTS_URL)
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        registry.unpack_tarball(resp.content, path)
    except (requests.RequestException, tarfile.TarError):
        registry.download_artifacts("latest", path, horizon=horizon)


class PortfolioRequest(BaseModel):
    weights: dict[str, float] = Field(
        ..., min_length=1,
        description="Ticker -> portfolio weight. Shorts negative; weights "
                    "need not sum to 1.",
        examples=[{"AAPL": 0.4, "MSFT": 0.4, "XOM": 0.2}],
    )
    optimized: bool = Field(
        False,
        description="Set true if the weights came from optimizing against "
                    "this model; reported vols then include the Shepard "
                    "second-order correction.",
    )
    lookthrough: bool = Field(
        True,
        description="Expand ETF/fund tickers into their filed N-PORT "
                    "holdings before the portfolio math runs. Funds the "
                    "model cannot cover are reported in lookthrough.notes.",
    )


class StressRequest(BaseModel):
    weights: dict[str, float] = Field(..., min_length=1)
    factor_shocks: dict[str, float] = Field(
        ..., min_length=1,
        description="Factor -> shock in return units (-0.10 = -10%). "
                    "GET /api/v1/meta for valid factor names.",
        examples=[{"market": -0.10, "momentum": -0.05}],
    )


def create_app(model: RiskModel | None = None,
               site_dir: str | Path | None = None,
               model_sh: RiskModel | None = None) -> FastAPI:
    state: dict = {"model": model, "model_sh": model_sh,
                   "error": None, "error_sh": None}
    # Premium scaffold: when RISKPRISM_PREMIUM_KEYS is set (comma-separated
    # tokens), the short-horizon surface requires one via
    # `Authorization: Bearer <key>`. Unset (the default) = everything free.
    premium_keys = {k.strip() for k in
                    os.environ.get("RISKPRISM_PREMIUM_KEYS", "").split(",")
                    if k.strip()}

    # Hosted MCP over streamable HTTP: a stateless session manager wrapped
    # around the same low-level server the stdio `riskprism-mcp` runs — one
    # tool surface, two transports. A fresh manager per app instance keeps
    # its run-once lifespan compatible with test factories.
    mcp_manager = StreamableHTTPSessionManager(
        app=_agent_tools.mcp._mcp_server, event_store=None,
        json_response=True, stateless=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["model"] is None:
            artifacts = Path(os.environ.get("RISKPRISM_ARTIFACTS", "artifacts"))
            try:
                _ensure_artifacts(artifacts)
                state["model"] = RiskModel.load(artifacts)
            except Exception as exc:  # keep the site up even if artifacts fail
                state["error"] = f"{type(exc).__name__}: {exc}"
        sh_env = os.environ.get("RISKPRISM_ARTIFACTS_SH")
        if state["model_sh"] is None and sh_env is None:
            state["error_sh"] = ("short-horizon artifacts not configured "
                                 "(set RISKPRISM_ARTIFACTS_SH)")
        elif state["model_sh"] is None:
            artifacts_sh = Path(sh_env)
            try:
                _ensure_artifacts(artifacts_sh,
                                  url=os.environ.get("RISKPRISM_ARTIFACTS_SH_URL",
                                                     DEFAULT_ARTIFACTS_SH_URL),
                                  horizon="short")
                state["model_sh"] = RiskModel.load(artifacts_sh)
            except Exception as exc:  # SH is optional; medium stays up
                state["error_sh"] = f"{type(exc).__name__}: {exc}"
        if state["model"] is not None:
            # the MCP tools lazily load from $RISKPRISM_ARTIFACTS; hand them
            # the already-loaded models instead of second copies
            _agent_tools._model = state["model"]
        if state["model_sh"] is not None:
            _agent_tools._model_sh = state["model_sh"]
        async with mcp_manager.run():
            yield

    app = FastAPI(
        title="riskprism API",
        summary="Open-source US equity factor risk model. Free, no key.",
        description=(
            "Barra-style factor risk model (market + 9 styles + 30 industries), "
            "rebuilt weekly from SEC EDGAR and market data, validated in public. "
            "Weights are portfolio weights; shorts are negative; they need not "
            "sum to 1. All volatilities are annualized decimals (0.20 = 20%/yr). "
            "Not investment advice."
        ),
        version=os.environ.get("RISKPRISM_VERSION", "v1"),
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"],
        allow_methods=["GET", "POST"], allow_headers=["*"],
    )

    def m(horizon: str = "medium", auth: str | None = None) -> RiskModel:
        if horizon == "short":
            if premium_keys:
                key = (auth or "").removeprefix("Bearer ").strip()
                if key not in premium_keys:
                    raise HTTPException(
                        402, detail="The short-horizon model requires an API "
                                    "key: Authorization: Bearer <key>")
            if state["model_sh"] is None:
                raise HTTPException(
                    503, detail=state["error_sh"] or "short-horizon model not loaded")
            return state["model_sh"]
        if state["model"] is None:
            raise HTTPException(503, detail=state["error"] or "model not loaded")
        return state["model"]

    HorizonQ = Query("medium", pattern="^(medium|short)$",
                     description="medium (default, free) or short — the "
                                 "responsive variant with halved half-lives")

    @app.get("/api/v1/health", tags=["meta"])
    def health() -> dict:
        return {"status": "ok" if state["model"] is not None else "degraded",
                "model_loaded": state["model"] is not None,
                "short_horizon_loaded": state["model_sh"] is not None,
                **({"error": state["error"]} if state["error"] else {}),
                **({"error_sh": state["error_sh"]} if state["error_sh"] else {})}

    @app.get("/api/v1/meta", tags=["meta"],
             summary="Model version, as-of date, factors, coverage")
    def meta(horizon: str = HorizonQ,
             authorization: str | None = Header(None)) -> dict:
        model = m(horizon, authorization)
        return {**model.meta, "factors": model.factors,
                "n_assets": int(len(model.exposures))}

    @app.get("/api/v1/registry", tags=["meta"],
             summary="Catalog of published model builds (versioned registry)")
    def registry(limit: int = Query(25, ge=1, le=100)) -> dict:
        from riskprism import registry as _registry
        try:
            builds = _registry.list_models()
        except Exception as exc:  # GitHub API unreachable or rate-limited
            raise HTTPException(
                503, detail=f"registry unavailable: {type(exc).__name__}: {exc}")
        return {"latest": next((b["tag"] for b in builds
                                if not b["prerelease"]), None),
                "artifact_assets": _registry.ASSETS,
                "builds": builds[:limit]}

    @app.get("/api/v1/factors", tags=["meta"],
             summary="Factor list, annualized vols, and covariance matrix")
    def factors(horizon: str = HorizonQ,
                authorization: str | None = Header(None)) -> dict:
        model = m(horizon, authorization)
        F = model.factor_covariance
        vols = {f: float(F.loc[f, f] ** 0.5) for f in model.factors}
        return {"factors": model.factors, "factor_vols": vols,
                "covariance": {f: {g: float(F.loc[f, g]) for g in model.factors}
                               for f in model.factors}}

    @app.get("/api/v1/assets/{ticker}", tags=["assets"],
             summary="Per-asset exposures and vol decomposition")
    def asset(ticker: str, horizon: str = HorizonQ,
              authorization: str | None = Header(None)) -> dict:
        try:
            return m(horizon, authorization).asset_risk(ticker)
        except KeyError:
            raise HTTPException(404, detail=f"{ticker.upper()} not covered "
                                            "by this model build") from None

    @app.get("/api/v1/coverage", tags=["assets"],
             summary="Which tickers the current build covers")
    def coverage(tickers: str = Query(..., description="Comma-separated",
                                      examples=["AAPL,MSFT,BRK.B"])) -> dict:
        return m().coverage([t.strip().upper() for t in tickers.split(",")
                             if t.strip()])

    @app.post("/api/v1/portfolio-risk", tags=["portfolio"],
              summary="Full risk report: vol decomposition + contributions")
    def portfolio_risk(req: PortfolioRequest, horizon: str = HorizonQ,
                       authorization: str | None = Header(None)) -> dict:
        model = m(horizon, authorization)
        if req.lookthrough:
            from riskprism.lookthrough import portfolio_risk_lookthrough
            return portfolio_risk_lookthrough(model, req.weights,
                                              optimized=req.optimized)
        return model.portfolio_risk(req.weights, optimized=req.optimized)

    @app.get("/api/v1/funds/{ticker}", tags=["portfolio"],
             summary="ETF/fund look-through risk from filed N-PORT holdings")
    def fund(ticker: str, horizon: str = HorizonQ,
             authorization: str | None = Header(None)) -> dict:
        """Resolves the fund's latest SEC N-PORT holdings to model tickers
        and runs the portfolio math on those weights. `404` when the
        ticker locates no fund filing; `422` when the model covers less
        than half of the holdings (bond and international funds)."""
        import requests as _requests

        from riskprism.lookthrough import FundCoverageError, fund_risk
        model = m(horizon, authorization)
        try:
            return fund_risk(model, ticker)
        except FundCoverageError as exc:
            raise HTTPException(
                422, detail={"message": str(exc), **exc.detail}) from None
        except KeyError as exc:
            raise HTTPException(404, detail=str(exc).strip("'\"")) from None
        except ValueError as exc:  # EDGAR User-Agent not configured
            raise HTTPException(503, detail=str(exc)) from None
        except _requests.RequestException as exc:
            raise HTTPException(
                502, detail=f"EDGAR unreachable: {type(exc).__name__}") from None

    @app.get("/api/v1/funds/{ticker}/holdings", tags=["portfolio"],
             summary="A fund's latest N-PORT holdings, resolved to tickers")
    def fund_holdings(ticker: str) -> dict:
        """The filed holdings the look-through runs on, before any model
        coverage is applied: `weights` are decimals of NAV per ticker.
        Independent of the model build. The weekly build reads SPY's
        here for its pre-publish check, because SEC blocks the CI
        runners. `404` when the ticker locates no fund filing."""
        import requests as _requests

        from riskprism.lookthrough import _default_client
        try:
            return _default_client().holdings(ticker).to_dict()
        except KeyError as exc:
            raise HTTPException(404, detail=str(exc).strip("'\"")) from None
        except ValueError as exc:  # EDGAR User-Agent not configured
            raise HTTPException(503, detail=str(exc)) from None
        except _requests.RequestException as exc:
            raise HTTPException(
                502, detail=f"EDGAR unreachable: {type(exc).__name__}") from None

    @app.post("/api/v1/stress-test", tags=["portfolio"],
              summary="Linear P&L estimate under factor shocks")
    def stress_test(req: StressRequest, horizon: str = HorizonQ,
                    authorization: str | None = Header(None)) -> dict:
        try:
            return m(horizon, authorization).stress_test(
                req.weights, req.factor_shocks)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from None

    class _MCPBridge(Response):
        """Hands the raw ASGI exchange to the MCP session manager.

        FastAPI awaits the returned response as an ASGI app, so the
        manager gets the untouched receive channel (the endpoint never
        reads the body) and full control of the send side — which a
        streamable-HTTP transport needs.
        """

        async def __call__(self, scope, receive, send):
            await mcp_manager.handle_request(scope, receive, send)

    @app.api_route("/mcp", methods=["POST", "GET", "DELETE"],
                   include_in_schema=False)
    async def mcp_route(request: Request) -> Response:
        return _MCPBridge()

    site = Path(site_dir if site_dir is not None
                else os.environ.get("RISKPRISM_SITE", "site"))
    if site.is_dir():
        app.mount("/", StaticFiles(directory=site, html=True), name="site")
    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))


if __name__ == "__main__":
    main()
