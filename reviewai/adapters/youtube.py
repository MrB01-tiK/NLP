import re
from urllib.parse import parse_qs

from .base import Adapter


class YouTubeAdapter(Adapter):
    key = 'youtube'
    name = 'YouTube / Shorts'
    hosts = ('youtube.com', 'youtu.be')
    mode = 'api'
    kind = 'comment'
    requires_key = 'youtube_key'
    reason = 'Официальный YouTube Data API v3; требуется YOUTUBE_API_KEY.'

    def identify(self, parts):
        path = parts.path.strip('/').split('/')
        video_id = None
        if parts.hostname == 'youtu.be':
            video_id = path[0]
        elif path[0] in ('shorts', 'live', 'embed') and len(path) == 2:
            video_id = path[1]
        elif parts.path == '/watch':
            video_id = parse_qs(parts.query).get('v', [''])[0]
        if not video_id or not re.fullmatch(r'[\w-]{11}', video_id, flags=re.ASCII):
            raise ValueError('Нужна ссылка на конкретное видео YouTube, Shorts или завершённую трансляцию.')
        return video_id

    def canonical(self, identifier):
        return 'https://www.youtube.com/watch?v=' + identifier
