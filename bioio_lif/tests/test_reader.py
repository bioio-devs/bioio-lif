#!/usr/bin/env python
# -*- coding: utf-8 -*-

import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from bioio_base import dimensions, exceptions, test_utilities
from liffile import LifFile

from bioio_lif import Reader

from .conftest import LOCAL_RESOURCES_DIR

FLIM_MAPS = [
    "Intensity",
    "Fast Flim",
    "Standard Deviation",
    "Phasor Real",
    "Phasor Imaginary",
    "Phasor Intensity",
]

FLIM_SINGLE_CHANNEL_SCENES = (
    "100um Lumenoid",
    "100um Lumenoid/FLIM",
    "FLIM with TL PMT 2",
    "FLIM with TL PMT 2/FLIM Compressed",
    "FLIM with TL PMT 3 LUT",
)

FLIM_MULTI_CHANNEL_SCENES = (
    "flipt_actin_mannitol",
    "flipt_actin_mannitol/FLIM",
    "neg_ctrol",
    "neg_ctrol/FLIM",
)


@pytest.mark.parametrize(
    "filename, "
    "set_scene, "
    "expected_scenes, "
    "expected_shape, "
    "expected_dtype, "
    "expected_dims_order, "
    "expected_channel_names, "
    "expected_physical_pixel_sizes",
    [
        (
            "s_1_t_1_c_2_z_1.lif",
            "PEI_laminin_35k",
            ("PEI_laminin_35k",),
            (1, 2, 1, 2048, 2048),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Gray--TL-BF--EMP_BF", "Green--FLUO--GFP"],
            (None, 0.325, 0.325),
        ),
        (
            "s_1_t_4_c_2_z_1.lif",
            "b2_001_Crop001_Resize001",
            ("b2_001_Crop001_Resize001",),
            (4, 2, 1, 614, 614),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Gray--TL-PH--EMP_BF", "Green--FLUO--GFP"],
            (None, 0.33914910277324634, 0.33914910277324634),
        ),
        (
            "tiled.lif",
            "TileScan_002",
            ("TileScan_002",),
            (165, 1, 4, 1, 512, 512),
            np.uint8,
            dimensions.DEFAULT_DIMENSION_ORDER_WITH_MOSAIC_TILES,
            ["Gray", "Red", "Green", "Cyan"],
            (None, 0.2006131115459883, 0.2006131115459883),
        ),
        # A tile scan with a single tile is not a mosaic
        (
            "single_tile_scan.lif",
            "sg30 control 48 hr after transfection 10x",
            (
                "sg30 control 48 hr after transfection",
                "sg30 control 48 hr after transfection 10x",
                "sg30 control 48 hr after transfection_higher exposure",
            ),
            (1, 3, 1, 1024, 1024),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER,
            ["Gray--TL-BF--EMP_BF", "Red--FLUO--TXR", "Green"],
            (None, 1.3182248289345062, 1.3182248289345062),
        ),
        # FLIM maps on a 2x binned grid, with a z-stack
        (
            "flim_single_channel.lif",
            "100um Lumenoid/FLIM",
            FLIM_SINGLE_CHANNEL_SCENES,
            (1, 6, 3, 16, 16),
            np.float32,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [f"Flipper TR {m}" for m in FLIM_MAPS],
            (2.2170825, 0.5990620666666666, 0.5990620666666666),
        ),
        # Only one of the two parent channels is photon counting
        (
            "flim_single_channel.lif",
            "FLIM with TL PMT 2/FLIM Compressed",
            FLIM_SINGLE_CHANNEL_SCENES,
            (1, 6, 1, 16, 16),
            np.float32,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [f"Flipper TR {m}" for m in FLIM_MAPS],
            (None, 0.5990620666666666, 0.5990620666666666),
        ),
        # Two FLIM channels over time
        (
            "flim_multi_channel.lif",
            "flipt_actin_mannitol/FLIM",
            FLIM_MULTI_CHANNEL_SCENES,
            (2, 12, 3, 16, 16),
            np.float32,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [f"{dye} {m}" for dye in ("Flipper TR", "ALEXA 647") for m in FLIM_MAPS],
            (2.568375, 0.5201008666666667, 0.5201008666666667),
        ),
        # The maps hold more z-planes than were acquired, so the extra are dropped
        (
            "flim_multi_channel.lif",
            "neg_ctrol/FLIM",
            FLIM_MULTI_CHANNEL_SCENES,
            (1, 18, 3, 32, 32),
            np.float32,
            dimensions.DEFAULT_DIMENSION_ORDER,
            [
                f"{dye} {m}"
                for dye in ("EGFP", "Flipper TR", "iRFP660")
                for m in FLIM_MAPS
            ],
            (2.1525867499999998, 0.4595583870967742, 0.4595583870967742),
        ),
        # RGB images store their colors as samples
        (
            "flim_single_channel.lif",
            "FLIM with TL PMT 3 LUT",
            FLIM_SINGLE_CHANNEL_SCENES,
            (1, 1, 1, 32, 32, 3),
            np.uint16,
            dimensions.DEFAULT_DIMENSION_ORDER + "S",
            [0],
            (None, 0.29015322580645164, 0.29015322580645164),
        ),
        pytest.param(
            "example.txt",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.UnsupportedFileFormatError),
        ),
        pytest.param(
            "3d-cell-viewer.ome.tiff",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            marks=pytest.mark.xfail(raises=exceptions.UnsupportedFileFormatError),
        ),
    ],
)
def test_lif_reader(
    filename: str,
    set_scene: str,
    expected_scenes: Tuple[str, ...],
    expected_shape: Tuple[int, ...],
    expected_dtype: np.dtype,
    expected_dims_order: str,
    expected_channel_names: List[str],
    expected_physical_pixel_sizes: Tuple[
        Optional[float], Optional[float], Optional[float]
    ],
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Run checks
    test_utilities.run_image_file_checks(
        ImageContainer=Reader,
        image=uri,
        set_scene=set_scene,
        expected_scenes=expected_scenes,
        expected_current_scene=set_scene,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
        expected_dims_order=expected_dims_order,
        expected_channel_names=expected_channel_names,
        expected_physical_pixel_sizes=expected_physical_pixel_sizes,
        expected_metadata_type=ET.Element,
    )


@pytest.mark.parametrize("filename", ["s_1_t_1_c_2_z_1.lif", "s_1_t_4_c_2_z_1.lif"])
@pytest.mark.parametrize("chunk_dims", ["ZYX", "TYX", "CYX"])
@pytest.mark.parametrize("get_dims", ["ZYX", "TYX"])
def test_sanity_check_correct_indexing(
    filename: str,
    chunk_dims: str,
    get_dims: str,
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Construct reader
    reader = Reader(uri, chunk_dims=chunk_dims, is_x_and_y_swapped=True)

    # Pull a chunk from LifReader
    chunk_from_lif_reader = reader.get_image_dask_data(get_dims).compute()

    with LifFile(uri) as lif:
        lif_img = lif.images[0]
        selection: Dict[str, Optional[int]] = {
            dim: 0 for dim in lif_img.dims if dim not in ["Y", "X"]
        }
        if get_dims[0] in selection:
            selection[get_dims[0]] = None
        chunk_from_liffile = lif_img.frames(**selection).asarray()

    # liffile drops length-1 dimensions, add it back for comparison
    if get_dims[0] not in lif_img.dims:
        chunk_from_liffile = chunk_from_liffile[np.newaxis]

    # Compare
    np.testing.assert_array_equal(chunk_from_lif_reader, chunk_from_liffile)


@pytest.mark.parametrize(
    "tiles_filename, stitched_filename, tiles_set_scene, stitched_set_scene, ",
    [
        (
            "tiled.lif",
            "merged-tiles.lif",
            "TileScan_002",
            "TileScan_002_Merging",
        ),
        # s_1_t_4_c_2_z_1.lif has no mosaic tiles
        pytest.param(
            "s_1_t_4_c_2_z_1.lif",
            "merged-tiles.lif",
            "b2_001_Crop001_Resize001",
            "TileScan_002_Merging",
            marks=pytest.mark.xfail(raises=exceptions.InvalidDimensionOrderingError),
        ),
    ],
)
def test_lif_reader_mosaic_stitching(
    tiles_filename: str,
    stitched_filename: str,
    tiles_set_scene: str,
    stitched_set_scene: str,
) -> None:
    # Construct full filepath
    tiles_uri = LOCAL_RESOURCES_DIR / tiles_filename
    stitched_uri = LOCAL_RESOURCES_DIR / stitched_filename

    # Construct reader
    tiles_reader = Reader(tiles_uri, is_x_and_y_swapped=True)
    stitched_reader = Reader(stitched_uri)

    # Run checks
    test_utilities.run_reader_mosaic_checks(
        tiles_reader=tiles_reader,
        stitched_reader=stitched_reader,
        tiles_set_scene=tiles_set_scene,
        stitched_set_scene=stitched_set_scene,
    )


@pytest.mark.parametrize(
    "filename, "
    "set_scene, "
    "expected_tile_dims, "
    "select_tile_index, "
    "expected_tile_top_left",
    [
        (
            "tiled.lif",
            "TileScan_002",
            (512, 512),
            0,
            (5110, 7154),
        ),
        (
            "tiled.lif",
            "TileScan_002",
            (512, 512),
            50,
            (3577, 4599),
        ),
        (
            "tiled.lif",
            "TileScan_002",
            (512, 512),
            3,
            (5110, 5621),
        ),
        (
            "tiled.lif",
            "TileScan_002",
            (512, 512),
            164,
            (0, 0),
        ),
        pytest.param(
            "tiled.lif",
            "TileScan_002",
            (512, 512),
            999,
            None,
            marks=pytest.mark.xfail(raises=IndexError),
        ),
        pytest.param(
            "merged-tiles.lif",
            "TileScan_002_Merging",
            None,
            None,
            None,
            # Doesn't have mosaic tiles
            marks=pytest.mark.xfail(raises=AssertionError),
        ),
    ],
)
def test_lif_reader_mosaic_tile_inspection(
    filename: str,
    set_scene: str,
    expected_tile_dims: Tuple[int, int],
    select_tile_index: int,
    expected_tile_top_left: Tuple[int, int],
) -> None:
    # Construct full filepath
    uri = LOCAL_RESOURCES_DIR / filename

    # Construct reader
    reader = Reader(uri, is_x_and_y_swapped=True)
    reader.set_scene(set_scene)

    # Check basics
    assert reader.mosaic_tile_dims is not None
    assert reader.mosaic_tile_dims.Y == expected_tile_dims[0]
    assert reader.mosaic_tile_dims.X == expected_tile_dims[1]

    # Pull tile info for compare
    tile_y_pos, tile_x_pos = reader.get_mosaic_tile_position(select_tile_index)
    assert tile_y_pos == expected_tile_top_left[0]
    assert tile_x_pos == expected_tile_top_left[1]

    # Pull actual pixel data to compare
    tile_from_m_index = reader.get_image_dask_data(
        reader.dims.order.replace(dimensions.DimensionNames.MosaicTile, ""),
        M=select_tile_index,
    ).compute()
    tile_from_position = reader.mosaic_xarray_dask_data[
        :,
        :,
        :,
        tile_y_pos : (tile_y_pos + reader.mosaic_tile_dims.Y),
        tile_x_pos : (tile_x_pos + reader.mosaic_tile_dims.X),
    ].compute()

    # (sanity-check) Make sure they are the same shape before shaving pixels
    assert tile_from_position.shape == tile_from_m_index.shape

    # Remove the first Y and X pixels
    # The stitched tiles overlap each other by 1px each so this is just
    # ignoring what would be overlap / cleaned up
    tile_from_m_index = tile_from_m_index[:, :, :, 1:, 1:]
    tile_from_position = tile_from_position[:, :, :, 1:, 1:]

    # Assert equal
    np.testing.assert_array_equal(tile_from_m_index, tile_from_position)


@pytest.mark.parametrize(
    "channel_xml, expected_channel_names",
    [
        # Every channel has a matching detail
        (
            """
            <root><Image>
            <ChannelDescription LUTName="Gray"/>
            <ChannelDescription LUTName="Green"/>
            <WideFieldChannelInfo LUT="Gray"
                ContrastingMethodName="TL-BF" FluoCubeName="EMP_BF"/>
            <WideFieldChannelInfo LUT="Green"
                ContrastingMethodName="FLUO" FluoCubeName="GFP"/>
            </Image></root>
            """,
            ["Gray--TL-BF--EMP_BF", "Green--FLUO--GFP"],
        ),
        # Fewer details than channels: unmatched channels fall back to their own
        # LUTName instead of forcing every channel onto the fallback (issue #49)
        (
            """
            <root><Image>
            <ChannelDescription LUTName="Gray"/>
            <ChannelDescription LUTName="Green"/>
            <ChannelDescription LUTName="Red"/>
            <ChannelDescription LUTName="Blue"/>
            <WideFieldChannelInfo LUT="Gray"
                ContrastingMethodName="TL-BF" FluoCubeName="EMP_BF"/>
            <WideFieldChannelInfo LUT="Green"
                ContrastingMethodName="FLUO" FluoCubeName="GFP"/>
            <WideFieldChannelInfo LUT="Red"
                ContrastingMethodName="FLUO" FluoCubeName="RFP"/>
            </Image></root>
            """,
            ["Gray--TL-BF--EMP_BF", "Green--FLUO--GFP", "Red--FLUO--RFP", "Blue"],
        ),
        # No details at all: every channel uses its LUTName
        (
            """
            <root><Image>
            <ChannelDescription LUTName="Gray"/>
            <ChannelDescription LUTName="Red"/>
            </Image></root>
            """,
            ["Gray", "Red"],
        ),
    ],
)
def test_channel_name_matching(
    channel_xml: str,
    expected_channel_names: List[str],
) -> None:
    xml = ET.fromstring(channel_xml)
    sizes = {"T": 1, "C": len(expected_channel_names), "Z": 1, "Y": 2, "X": 2}

    coords, _ = Reader._get_coords_and_physical_px_sizes(xml, sizes)

    assert list(coords[dimensions.DimensionNames.Channel]) == expected_channel_names


def test_channel_names_skipped_when_they_describe_samples() -> None:
    # RGB images describe their colors as channels but store them as samples
    xml = ET.fromstring(
        """
        <root><Image>
        <ChannelDescription LUTName="Red"/>
        <ChannelDescription LUTName="Green"/>
        <ChannelDescription LUTName="Blue"/>
        </Image></root>
        """
    )
    sizes = {"T": 1, "C": 1, "Z": 1, "Y": 2, "X": 2}

    coords, _ = Reader._get_coords_and_physical_px_sizes(xml, sizes)

    assert dimensions.DimensionNames.Channel not in coords


def test_unitless_dimensions_have_no_physical_pixel_size() -> None:
    # Leica writes 1 m per pixel for images without physical units
    xml = ET.fromstring(
        """
        <root><Image>
        <DimensionDescription DimID="1" NumberOfElements="512" Length="5.11e+02"
            Unit="m"/>
        <DimensionDescription DimID="2" NumberOfElements="300" Length="2.99e+02"
            Unit="m"/>
        </Image></root>
        """
    )
    sizes = {"T": 1, "C": 1, "Z": 1, "Y": 300, "X": 512}

    coords, px_sizes = Reader._get_coords_and_physical_px_sizes(xml, sizes)

    assert px_sizes == (None, None, None)
    assert dimensions.DimensionNames.SpatialX not in coords


def test_flim_channels_follow_parent_channel_order() -> None:
    # The synthetic intensity grows with the channel index
    reader = Reader(LOCAL_RESOURCES_DIR / "flim_multi_channel.lif")
    reader.set_scene("neg_ctrol/FLIM")

    data = reader.get_image_data("CZYX")
    intensity_means = data[::6].mean(axis=(1, 2, 3))

    assert list(intensity_means) == sorted(intensity_means)


def test_tile_origins_follow_tile_scan_flags_and_overrides() -> None:
    # tiled.lif is FlipX=1 FlipY=1 SwapXY=1 with a 511 px stage step
    reader = Reader(LOCAL_RESOURCES_DIR / "tiled.lif")
    reader.set_scene("TileScan_002")
    positions = reader.get_mosaic_tile_positions()
    assert positions[0] == (5110, 7154)
    assert positions[1] == (5110, 6643)
    assert positions[15] == (4599, 7154)

    unflipped = Reader(
        LOCAL_RESOURCES_DIR / "tiled.lif",
        is_x_flipped=False,
        is_y_flipped=False,
        is_x_and_y_swapped=False,
    )
    unflipped.set_scene("TileScan_002")
    positions = unflipped.get_mosaic_tile_positions()
    assert positions[0] == (0, 0)
    assert positions[1] == (511, 0)
    assert positions[15] == (0, 511)
