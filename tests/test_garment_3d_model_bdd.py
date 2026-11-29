"""
BDD acceptance tests (pytest-bdd) for tests/features/garment_3d_model.feature (TS02).

They reuse the doubles of test_http_api.py: the Digital Closet is simulated with
httpx.MockTransport and the 3D engine with FakeGenerator, so no GPU is required.

Run:  pytest tests/test_garment_3d_model_bdd.py
"""
import httpx
import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from tryon.infrastructure.catalog.digital_closet_catalog import DigitalClosetCatalog

from .fakes import GLASSES_ID
from .test_http_api import DC, OTHER_USER_GARMENT, P, TOKEN, TOP_ID, fake_digital_closet, make_client

scenarios("features/garment_3d_model.feature")

AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def ctx():
    return {}


def _client(tmp_path, transport_handler=fake_digital_closet):
    catalog = DigitalClosetCatalog(DC, transport=httpx.MockTransport(transport_handler))
    return make_client(tmp_path, catalog)


@given("an authenticated user who owns a pair of sunglasses in the digital closet")
@given("an authenticated user who owns a top in the digital closet")
@given("an authenticated user")
def authenticated_user(ctx, tmp_path):
    ctx["client"] = _client(tmp_path)
    ctx["headers"] = AUTH


@given("a user who is not authenticated")
def anonymous_user(ctx, tmp_path):
    ctx["client"] = _client(tmp_path)
    ctx["headers"] = {}


@given("an authenticated user and the digital closet is not available")
def closet_down(ctx, tmp_path):
    def down(request):
        raise httpx.ConnectError("connection refused")
    ctx["client"] = _client(tmp_path, down)
    ctx["headers"] = AUTH


def _generate(ctx, garment_id):
    ctx["response"] = ctx["client"].post(f"{P}/garments/{garment_id}/model", headers=ctx["headers"])


@when("the user requests the 3D model of the sunglasses")
def request_sunglasses(ctx):
    _generate(ctx, GLASSES_ID)


@when("the user requests the 3D model of the top")
def request_top(ctx):
    _generate(ctx, TOP_ID)


@when("the user requests the 3D model of a garment of another user")
def request_other_user(ctx):
    _generate(ctx, OTHER_USER_GARMENT)


@when("the user downloads the 3D model of the sunglasses without generating it")
def download_without_generating(ctx):
    ctx["response"] = ctx["client"].get(f"{P}/garments/{GLASSES_ID}/model", headers=ctx["headers"])


@then(parsers.parse('the model is created with the status "{status}"'))
def model_created(ctx, status):
    response = ctx["response"]
    assert response.status_code == 201, response.text
    assert response.json()["garment_id"] == GLASSES_ID
    assert response.json()["status"] == status


@then("the model can be downloaded as a glTF binary file")
def model_downloadable(ctx):
    response = ctx["client"].get(f"{P}/garments/{GLASSES_ID}/model", headers=ctx["headers"])
    assert response.status_code == 200
    assert response.headers["content-type"] == "model/gltf-binary"


@then("the model is marked as ready for augmented reality")
def model_ar_ready(ctx):
    response = ctx["client"].get(f"{P}/garments/{GLASSES_ID}/model/info", headers=ctx["headers"])
    assert response.status_code == 200
    assert response.json()["badge"] == "AR_READY"


@then(parsers.parse('the request is rejected with the status {status:d} and the code "{code}"'))
def rejected(ctx, status, code):
    response = ctx["response"]
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
