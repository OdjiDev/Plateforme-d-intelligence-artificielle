from fastapi.testclient import TestClient


def test_ui_index_is_served(client: TestClient):
    response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Plateforme d'Intelligence Artificielle" in body
    assert "./styles.css" in body
    assert "./app.js" in body


def test_ui_assets_are_served(client: TestClient):
    styles = client.get("/ui/styles.css")
    assert styles.status_code == 200
    assert styles.headers["content-type"].startswith("text/css")

    script = client.get("/ui/app.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]


def test_ui_redirects_without_trailing_slash(client: TestClient):
    response = client.get("/ui", follow_redirects=False)
    assert response.status_code in {301, 307}
    assert response.headers["location"].endswith("/ui/")


def test_root_advertises_the_web_ui(client: TestClient):
    payload = client.get("/").json()
    assert payload["ui"] == "/ui/"
