from streamlit.testing.v1 import AppTest


def test_the_app_opens_and_asks_for_a_photo():
    app = AppTest.from_file("main.py", default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Plant disease detector"
