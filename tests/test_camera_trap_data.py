from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import geopandas as gpd
import httpx
import pandas as pd
import pytest

from naturecubepy.api import (
    auth_headers,
    get_camera_trap_data,
    get_camera_trap_images,
    get_media_url,
)
from naturecubepy.schema import MediaRecordAPIFlat, SignedURLResponse


def _station_frame(project_system_record_id: int, datatype: str, longitude: float, latitude: float) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "project_system_record_id": [project_system_record_id],
            "device_id": [f"device-{datatype}"],
            "measurement_type": ["Camera"],
            "data_type": [datatype],
        },
        geometry=gpd.points_from_xy([longitude], [latitude]),
        crs="EPSG:4326",
    )


def _media_record(project_system_record_id: int, segment_record_id: int) -> MediaRecordAPIFlat:
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MediaRecordAPIFlat(
        label_id=segment_record_id,
        label=f"label-{segment_record_id}",
        common_name=None,
        segment_start_timestamp=timestamp,
        segment_end_timestamp=timestamp,
        media_file_record_id=segment_record_id,
        media_file_reference_location=f"media-{segment_record_id}.jpg",
        media_file_created_at=timestamp,
        project_system_record_id_fk=project_system_record_id,
        duration_in_seconds=10.0,
        file_size=1.0,
        number_of_individuals=1,
        segment_record_id=segment_record_id,
        label_record_id=segment_record_id,
        prediction_accuracy=99.0,
        manager_verified=False,
        labeller_verified=False,
    )


@pytest.fixture()
def hdr():
    return auth_headers("test-api-key")


def test_get_camera_trap_data_returns_image_and_video_without_duplicate_columns(hdr):
    image_stations = _station_frame(101, "image", 12.1, -0.1)
    video_stations = _station_frame(202, "video", 12.2, -0.2)
    all_camera_stations = pd.concat([image_stations, video_stations], ignore_index=True)

    def fake_fetch_station_features(_hdr, datatype):
        return image_stations if datatype == "image" else video_stations

    def fake_get_media_assets_df(_hdr, datatype, project_system_record_ids=None, **_kwargs):
        psr_ids = project_system_record_ids or []
        assert psr_ids
        return pd.DataFrame(
            [
                _media_record(int(psr_ids[0]), 1 if datatype == "image" else 2).model_dump(mode="json")
            ]
        )

    with (
        patch("naturecubepy.api.fetch_station_features", side_effect=fake_fetch_station_features),
        patch("naturecubepy.api.get_media_assets_df", side_effect=fake_get_media_assets_df),
    ):
        result = get_camera_trap_data(hdr)

    assert set(result["data_type"]) == {"image", "video"}
    assert "latitude" in result.columns
    assert "longitude" in result.columns
    assert not any(column.endswith("_x") or column.endswith("_y") for column in result.columns)
    assert result["label"].tolist() == ["label-1", "label-2"]


def test_get_camera_trap_data_raises_when_station_ids_missing(hdr):
    stations = gpd.GeoDataFrame(
        {"device_id": ["device-image"]},
        geometry=gpd.points_from_xy([12.1], [-0.1]),
        crs="EPSG:4326",
    )

    with patch("naturecubepy.api.fetch_station_features", return_value=stations):
        with pytest.raises(ValueError, match="project_system_record_id"):
            get_camera_trap_data(hdr)


def test_get_camera_trap_data_keeps_partial_results_when_one_datatype_fails(hdr):
    image_stations = _station_frame(101, "image", 12.1, -0.1)
    video_stations = _station_frame(202, "video", 12.2, -0.2)
    all_camera_stations = pd.concat([image_stations, video_stations], ignore_index=True)

    def fake_fetch_station_features(_hdr, datatype):
        return image_stations if datatype == "image" else video_stations

    def fake_get_media_assets_df(_hdr, datatype, project_system_record_ids=None, **_kwargs):
        psr_ids = project_system_record_ids or []
        psr_id = int(psr_ids[0])
        if datatype == "video":
            raise httpx.HTTPStatusError(
                "429",
                request=MagicMock(),
                response=MagicMock(status_code=429, headers={}),
            )
        return pd.DataFrame([_media_record(psr_id, 1).model_dump(mode="json")])

    with (
        patch("naturecubepy.api.fetch_station_features", side_effect=fake_fetch_station_features),
        patch("naturecubepy.api.get_media_assets_df", side_effect=fake_get_media_assets_df),
    ):
        result = get_camera_trap_data(hdr)

    assert len(result) == 1
    assert result["data_type"].iloc[0] == "image"


def test_get_camera_trap_data_keeps_unlabelled_excludes_blank_rows(hdr):
    stations = _station_frame(101, "image", 12.1, -0.1)

    labelled = _media_record(101, 1).model_dump(mode="json")
    unlabelled = _media_record(101, 2).model_dump(mode="json")
    unlabelled["label"] = None
    unlabelled["label_id"] = None
    blank = _media_record(101, 3).model_dump(mode="json")
    blank["blank"] = True

    with (
        patch("naturecubepy.api.fetch_station_features", return_value=stations),
        patch(
            "naturecubepy.api.get_media_assets_df",
            return_value=pd.DataFrame([labelled, unlabelled, blank]),
        ),
    ):
        result = get_camera_trap_data(hdr)

    # Match dashboard CSV: unlabelled yes, blank segments no.
    assert len(result) == 2
    assert result["label"].isna().sum() == 1
    assert not bool(result["blank"].any())


def test_get_camera_trap_data_can_restrict_to_image_only(hdr):
    image_stations = _station_frame(101, "image", 12.1, -0.1)
    video_stations = _station_frame(202, "video", 12.2, -0.2)
    all_camera_stations = pd.concat([image_stations, video_stations], ignore_index=True)
    called: list[str] = []

    def fake_get_media_assets_df(_hdr, datatype, project_system_record_ids=None, **_kwargs):
        called.append(datatype)
        psr_ids = project_system_record_ids or []
        return pd.DataFrame(
            [_media_record(int(psr_ids[0]), 1 if datatype == "image" else 2).model_dump(mode="json")]
        )

    with (
        patch("naturecubepy.api.fetch_station_features", return_value=all_camera_stations),
        patch("naturecubepy.api.get_media_assets_df", side_effect=fake_get_media_assets_df),
    ):
        result = get_camera_trap_data(hdr, data_type="image")

    assert called == ["image"]
    assert result["data_type"].tolist() == ["image"]
    assert result["label"].tolist() == ["label-1"]


def test_get_camera_trap_data_can_restrict_to_video_only(hdr):
    image_stations = _station_frame(101, "image", 12.1, -0.1)
    video_stations = _station_frame(202, "video", 12.2, -0.2)
    all_camera_stations = pd.concat([image_stations, video_stations], ignore_index=True)
    called: list[str] = []

    def fake_get_media_assets_df(_hdr, datatype, project_system_record_ids=None, **_kwargs):
        called.append(datatype)
        psr_ids = project_system_record_ids or []
        return pd.DataFrame(
            [_media_record(int(psr_ids[0]), 1 if datatype == "image" else 2).model_dump(mode="json")]
        )

    with (
        patch("naturecubepy.api.fetch_station_features", return_value=all_camera_stations),
        patch("naturecubepy.api.get_media_assets_df", side_effect=fake_get_media_assets_df),
    ):
        result = get_camera_trap_data(hdr, data_type="video")

    assert called == ["video"]
    assert result["data_type"].tolist() == ["video"]


def test_get_camera_trap_data_rejects_invalid_data_type(hdr):
    with pytest.raises(ValueError, match="data_type must be"):
        get_camera_trap_data(hdr, data_type="audio")  # type: ignore[arg-type]


def test_get_camera_trap_data_filters_by_species_server_side(hdr):
    stations = _station_frame(101, "image", 12.1, -0.1)
    captured: list[dict] = []

    def fake_get_media_assets_df(_hdr, datatype, project_system_record_ids=None, **kwargs):
        captured.append({"datatype": datatype, "psr_ids": project_system_record_ids, **kwargs})
        row = _media_record(101, 1).model_dump(mode="json")
        row["species"] = "Gorilla gorilla"
        return pd.DataFrame([row])

    with (
        patch("naturecubepy.api.fetch_station_features", return_value=stations),
        patch("naturecubepy.api.get_media_assets_df", side_effect=fake_get_media_assets_df),
    ):
        result = get_camera_trap_data(
            hdr, data_type="image", species="Gorilla gorilla"
        )

    assert len(result) == 1
    assert captured == [
        {
            "datatype": "image",
            "psr_ids": [101],
            "total_rows": None,
            "chunk_size": 1,
            "max_workers": 1,
            "species": "Gorilla gorilla",
        }
    ]


def test_get_camera_trap_data_species_filter_batches_all_stations(hdr):
    # A species recorded at one station must not trigger one filtered
    # request per station: all PSR IDs go in a single batched request.
    stations = pd.concat(
        [
            _station_frame(101, "video", 12.1, -0.1),
            _station_frame(202, "video", 12.2, -0.2),
            _station_frame(303, "video", 12.3, -0.3),
        ],
        ignore_index=True,
    )
    captured: list[dict] = []

    def fake_get_media_assets_df(_hdr, datatype, project_system_record_ids=None, **kwargs):
        captured.append(
            {"datatype": datatype, "psr_ids": project_system_record_ids, **kwargs}
        )
        row = _media_record(202, 9).model_dump(mode="json")
        row["species"] = "Gorilla gorilla"
        return pd.DataFrame([row])

    with (
        patch("naturecubepy.api.fetch_station_features", return_value=stations),
        patch("naturecubepy.api.get_media_assets_df", side_effect=fake_get_media_assets_df),
    ):
        result = get_camera_trap_data(
            hdr, data_type="video", species="Gorilla gorilla"
        )

    assert len(result) == 1
    assert len(captured) == 1
    assert captured[0]["psr_ids"] == [101, 202, 303]
    assert captured[0]["chunk_size"] == 3
    assert captured[0]["species"] == "Gorilla gorilla"


def test_get_camera_trap_data_species_filter_enforced_if_api_ignores_it(hdr):
    # Older deployments ignore the species query param and return everything;
    # the wrapper must still return only the requested species.
    stations = _station_frame(101, "image", 12.1, -0.1)
    gorilla = _media_record(101, 1).model_dump(mode="json")
    gorilla["species"] = "Gorilla gorilla"
    other = _media_record(101, 2).model_dump(mode="json")
    other["species"] = "Homo sapiens"

    with (
        patch("naturecubepy.api.fetch_station_features", return_value=stations),
        patch(
            "naturecubepy.api.get_media_assets_df",
            return_value=pd.DataFrame([gorilla, other]),
        ),
    ):
        result = get_camera_trap_data(
            hdr, data_type="image", species="Gorilla gorilla"
        )

    assert result["species"].tolist() == ["Gorilla gorilla"]


def test_get_media_assets_df_sends_species_as_query_param(hdr):
    captured: dict = {}

    def fake_post(_url, json=None, params=None, timeout=None):
        captured["params"] = params
        captured["json"] = json
        response = MagicMock()
        response.status_code = 200
        response.raise_for_status = MagicMock()
        response.json.return_value = [{"segment_record_id": 1}]
        return response

    with (
        patch("naturecubepy.api.httpx.post", side_effect=fake_post),
        patch(
            "naturecubepy.api.MediaRecordAPIFlat.model_validate",
            return_value=_media_record(101, 1),
        ),
    ):
        from naturecubepy.api import get_media_assets_df

        result = get_media_assets_df(
            hdr, "image", psr_ids=[101], species="Gorilla gorilla", max_workers=1
        )

    assert len(result) == 1
    assert captured["params"]["species"] == "Gorilla gorilla"
    assert captured["json"] == [101]


def test_get_media_url_calls_api_key_endpoint(hdr):
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = {
        "segment_record_id": 42,
        "signed_url": "https://storage.example/img.jpg?X-Goog-Signature=abc",
        "data_type": "image",
        "media_masked": False,
    }

    with patch("naturecubepy.api.httpx.get", return_value=response) as mock_get:
        result = get_media_url(hdr, 42)

    mock_get.assert_called_once_with(
        f"{hdr.root}getMediaURL/42/{hdr.key}",
        timeout=60.0,
    )
    assert isinstance(result, SignedURLResponse)
    assert result.segment_record_id == 42
    assert result.data_type == "image"
    assert result.signed_url.startswith("https://storage.example/")


def test_get_camera_trap_images_returns_signed_urls_without_download(hdr):
    def fake_get_media_url(_hdr, segment_record_id, *, timeout=60.0):
        return SignedURLResponse(
            segment_record_id=segment_record_id,
            signed_url=f"https://storage.example/{segment_record_id}.jpg",
            data_type="image",
            media_masked=False,
        )

    with patch("naturecubepy.api.get_media_url", side_effect=fake_get_media_url):
        result = get_camera_trap_images(hdr, [101, 102, 101])

    assert result["segment_record_id"].tolist() == [101, 102]
    assert result["signed_url"].tolist() == [
        "https://storage.example/101.jpg",
        "https://storage.example/102.jpg",
    ]
    assert "local_path" not in result.columns
    assert result["error"].isna().all()


def test_get_camera_trap_images_downloads_to_output_dir(hdr, tmp_path):
    def fake_get_media_url(_hdr, segment_record_id, *, timeout=60.0):
        return SignedURLResponse(
            segment_record_id=segment_record_id,
            signed_url=f"https://storage.example/{segment_record_id}.jpg",
            data_type="image",
            media_masked=False,
        )

    def fake_httpx_get(url, **_kwargs):
        response = MagicMock()
        response.raise_for_status = MagicMock()
        response.headers = {"content-type": "image/jpeg"}
        response.content = b"fake-bytes-" + url.encode()
        return response

    with (
        patch("naturecubepy.api.get_media_url", side_effect=fake_get_media_url),
        patch("naturecubepy.api.httpx.get", side_effect=fake_httpx_get),
    ):
        result = get_camera_trap_images(
            hdr, pd.Series([7, 8]), output_dir=tmp_path, max_workers=1
        )

    assert result["segment_record_id"].tolist() == [7, 8]
    paths = [tmp_path / "7.jpg", tmp_path / "8.jpg"]
    assert result["local_path"].tolist() == [str(p) for p in paths]
    assert paths[0].read_bytes().startswith(b"fake-bytes-")
    assert paths[1].exists()


def test_get_camera_trap_images_records_per_id_errors(hdr):
    def fake_get_media_url(_hdr, segment_record_id, *, timeout=60.0):
        if segment_record_id == 2:
            raise RuntimeError("boom")
        return SignedURLResponse(
            segment_record_id=segment_record_id,
            signed_url=f"https://storage.example/{segment_record_id}.jpg",
            data_type="image",
            media_masked=False,
        )

    with patch("naturecubepy.api.get_media_url", side_effect=fake_get_media_url):
        result = get_camera_trap_images(hdr, [1, 2], max_workers=1)

    assert result["segment_record_id"].tolist() == [1, 2]
    assert result.loc[0, "signed_url"] == "https://storage.example/1.jpg"
    assert pd.isna(result.loc[1, "signed_url"])
    assert "boom" in str(result.loc[1, "error"])


def test_get_camera_trap_images_empty_ids(hdr):
    result = get_camera_trap_images(hdr, [])
    assert result.empty
    assert list(result.columns) == [
        "segment_record_id",
        "signed_url",
        "data_type",
        "media_masked",
        "error",
    ]
