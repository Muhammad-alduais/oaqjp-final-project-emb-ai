import unittest
from unittest.mock import patch, Mock
from EmotionDetection.emotion_detection import emotion_detector


class TestEmotionDetection(unittest.TestCase):
    def _mock_response(self, emotions):
        mock_resp = Mock()
        mock_resp.status_code = 200
        mock_resp.text = '{"emotionPredictions":[{"emotion":' + \
            '{"anger": %s, "disgust": %s, "fear": %s, "joy": %s, "sadness": %s}}]}' % (
                emotions['anger'], emotions['disgust'], emotions['fear'], emotions['joy'], emotions['sadness']
            )
        return mock_resp

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_emotion_detector(self, mock_post):
        cases = [
            ("I am glad this happened", {"anger": 0.01, "disgust": 0.01, "fear": 0.01, "joy": 0.96, "sadness": 0.01}, "joy"),
            ("I am really mad about this", {"anger": 0.96, "disgust": 0.01, "fear": 0.01, "joy": 0.01, "sadness": 0.01}, "anger"),
            ("I feel disgusted just hearing about this", {"anger": 0.01, "disgust": 0.96, "fear": 0.01, "joy": 0.01, "sadness": 0.01}, "disgust"),
            ("I am so sad about this", {"anger": 0.01, "disgust": 0.01, "fear": 0.01, "joy": 0.01, "sadness": 0.96}, "sadness"),
            ("I am really afraid that this will happen", {"anger": 0.01, "disgust": 0.01, "fear": 0.96, "joy": 0.01, "sadness": 0.01}, "fear"),
        ]
        for text, emotions, expected in cases:
            mock_post.return_value = self._mock_response(emotions)
            result = emotion_detector(text)
            self.assertEqual(result['dominant_emotion'], expected)


if __name__ == '__main__':
    unittest.main()
