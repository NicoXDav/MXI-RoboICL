"""Shared native-triptych boundary collage contract for TRAIN and LIVE.

Only callers decide which causal boundaries may be packed.  This module owns
the pixels, dimensions, validation, and one system-prompt coordinate contract
so TRAIN and LIVE compression cannot silently drift apart.
"""
import base64
from functools import lru_cache
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from .observation_images import (
    TRIPTYCH_PANEL_SIZE_WH,
    _validate_image,
    image_encoding,
    validate_prompt_image,
)


BOUNDARY_SEPARATOR_HEIGHT = 96
BOUNDARY_TRIPTYCH_SIZE_WH = (
    TRIPTYCH_PANEL_SIZE_WH[0] * 3,
    TRIPTYCH_PANEL_SIZE_WH[1],
)
BOUNDARY_LOWER_Y_OFFSET = (
    TRIPTYCH_PANEL_SIZE_WH[1] + BOUNDARY_SEPARATOR_HEIGHT
)
BOUNDARY_SIZE_WH = (
    BOUNDARY_TRIPTYCH_SIZE_WH[0],
    TRIPTYCH_PANEL_SIZE_WH[1] * 2 + BOUNDARY_SEPARATOR_HEIGHT,
)


def boundary_compression_guidance(*, compress_train=False, compress_live=False):
    """Describe the mixed native/collage image coordinate systems once."""
    if type(compress_train) is not bool or type(compress_live) is not bool:
        raise ValueError('compression guidance flags must be boolean')
    if not (compress_train or compress_live):
        raise ValueError('compression guidance requires an enabled source')
    if compress_train and compress_live:
        enabled = 'TRAIN and fixed-LIVE causal boundary packing is enabled.'
        scope = 'TRAIN gaps and gaps between two fixed LIVE anchor chunks'
    elif compress_train:
        enabled = 'TRAIN-only causal boundary packing is enabled.'
        scope = 'TRAIN gaps'
    else:
        enabled = 'Fixed-LIVE causal boundary packing is enabled.'
        scope = 'gaps between two fixed LIVE anchor chunks'
    native_scope = (
        'Unpaired views, the rolling LIVE latest chunk, and the current LIVE observation '
        'remain native 1920x480 triptychs.'
    )
    return (
        f'{enabled} {native_scope} Only {scope} may contain a labelled 1920x1056 boundary '
        'image with PREVIOUS RESULT above, a 96-pixel TRAJECTORY_GAP separator, and NEXT '
        'START (or TRAIN FINAL OBSERVATION) below. The two panels are not adjacent trajectory '
        'frames unless their printed steps are equal; the machine-readable TRAJECTORY_GAP '
        'text remains authoritative. BOUNDARY_IMAGE_END closes a packed LIVE image only; it '
        'never means the episode ended. The lower NEXT START panel is the visual condition for '
        'the following action, never future evidence for the preceding action. Camera '
        'calibration and projected pixels remain local to each 640x480 camera tile; subtract '
        'the collage offsets before applying a camera K (and use the image-specific offsets '
        'listed below). For every native 1920x480 '
        'triptych, tile-local uv_tile=[u,v] maps to collage/image coordinates as left wrist '
        'uv_image=uv_tile+[0,0], head uv_image=uv_tile+[640,0], and right wrist '
        'uv_image=uv_tile+[1280,0]. For a 1920x1056 boundary collage, upper PREVIOUS RESULT '
        'uses those same offsets: left wrist uv_collage=uv_tile+[0,0], head '
        'uv_collage=uv_tile+[640,0], right wrist uv_collage=uv_tile+[1280,0]; lower NEXT '
        'START or FINAL OBSERVATION uses left wrist uv_collage=uv_tile+[0,576], head '
        'uv_collage=uv_tile+[640,576], right wrist uv_collage=uv_tile+[1280,576]. Thus the '
        'upper camera regions are [0,0,640,480), [640,0,1280,480), '
        '[1280,0,1920,480), the separator is y=[480,576), and the lower camera regions are '
        '[0,576,640,1056), [640,576,1280,1056), [1280,576,1920,1056), all as '
        'xyxy-exclusive bounds.'
    )


def validate_boundary_prompt_image(url, profile='native_jpeg', detail='original',
                                   image_layout='triptych'):
    """Accept either a native triptych or a controlled boundary collage."""
    try:
        validate_prompt_image(url, profile, detail, image_layout)
        return
    except ValueError as native_error:
        if profile != 'native_jpeg' or image_layout != 'triptych':
            raise native_error
    boundary_contract = image_encoding(profile, detail, image_layout)
    boundary_contract.update(
        max_size_wh=list(BOUNDARY_SIZE_WH),
        exact_size_wh=list(BOUNDARY_SIZE_WH),
    )
    _validate_image(url, boundary_contract)


def _data_url_image(url):
    if not isinstance(url, str) or not url.startswith('data:image/jpeg;base64,'):
        raise ValueError('Boundary packing requires JPEG data URLs')
    try:
        raw = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(BytesIO(raw)) as source:
            source.load()
            if (source.format != 'JPEG' or source.mode != 'RGB'
                    or source.size != BOUNDARY_TRIPTYCH_SIZE_WH):
                raise ValueError('Boundary source must be an RGB JPEG 1920x480 triptych')
            picture = source.copy()
    except (OSError, ValueError) as error:
        raise ValueError(f'Invalid boundary source image: {error}') from error
    return picture


@lru_cache(maxsize=1)
def _label_font():
    try:
        return ImageFont.truetype('DejaVuSansMono-Bold.ttf', 22)
    except OSError:
        return ImageFont.load_default()


@lru_cache(maxsize=64)
def compose_boundary(previous_url, next_url, previous_step, next_step,
                     source, final_observation=False):
    """Compose two validated native triptychs with an explicit gap label."""
    if (type(previous_step) is not int or type(next_step) is not int
            or not 0 <= previous_step <= next_step
            or source not in ('TRAIN', 'LIVE')
            or type(final_observation) is not bool
            or (source == 'LIVE' and final_observation)):
        raise ValueError('Boundary metadata is invalid')
    validate_prompt_image(previous_url, 'native_jpeg', 'original', 'triptych')
    validate_prompt_image(next_url, 'native_jpeg', 'original', 'triptych')
    previous = _data_url_image(previous_url)
    following = _data_url_image(next_url)
    try:
        width, panel_height = previous.size
        canvas = Image.new(
            'RGB', (width, panel_height * 2 + BOUNDARY_SEPARATOR_HEIGHT), '#141923'
        )
        canvas.paste(previous, (0, 0))
        canvas.paste(following, (0, BOUNDARY_LOWER_Y_OFFSET))
        draw = ImageDraw.Draw(canvas)
        font = _label_font()
        draw.rectangle((0, panel_height, width, panel_height + 3), fill='#55c7ff')
        draw.rectangle((0, BOUNDARY_LOWER_Y_OFFSET - 4,
                        width, BOUNDARY_LOWER_Y_OFFSET - 1), fill='#55ee91')
        lower_label = 'FINAL OBSERVATION' if final_observation else 'NEXT START'
        lower_note = ('end of TRAIN example' if final_observation
                      else ('visual condition for the next action' if source == 'TRAIN'
                            else 'visual condition for the next LIVE action'))
        source_label = '' if source == 'TRAIN' else ' | source=LIVE'
        draw.text((24, panel_height + 8),
                  f'ABOVE: PREVIOUS RESULT{source_label} | observation_step={previous_step}',
                  fill='#75d5ff', font=font)
        draw.text((24, panel_height + 37),
                  f'<TRAJECTORY_GAP> omitted_action_interval=[{previous_step},{next_step}) </TRAJECTORY_GAP>',
                  fill='#ffd265', font=font)
        draw.text((24, panel_height + 66),
                  f'BELOW: {lower_label}{source_label} | observation_step={next_step} | {lower_note}',
                  fill='#72f3a4', font=font)
        stream = BytesIO()
        canvas.save(stream, format='JPEG', quality=90, subsampling=0)
    finally:
        previous.close()
        following.close()
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
