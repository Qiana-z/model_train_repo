import logging
import time
import numpy
import const
from FlagEmbedding import FlagReranker
from typing import Dict, List, Union

logging.basicConfig(format='%(asctime)s %(levelname)-8s %(thread)d [%(filename)s:%(lineno)d] %(message)s',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

def print_log(cost):
    speed = "normal speed"
    if cost > 0.1:
        speed = "too slow"
    msg = "【{}】{}, cost {:.5f} seconds".format(const.model_name, speed, cost)
    print(msg)
    logger.info(msg)


class EndpointHandler:

    # 类的实例初始化必须有，代码可以直接贴官方文档给的示例
    def __init__(self):
        # load bge_reranker_base
        self.model = FlagReranker(const.model_dir, use_fp16=True)
        # do some warmup
        self.warmup()

    def toPairs(self, query: str, docs: List[str]):
        pairs = []
        for doc in docs:
            pairs.append((query, doc))
        return pairs

    def _sigmoid(self, z) -> float:
        return 1 / (1 + numpy.exp(-z))

    def getScores(self, query: str, docs: List[str]) -> List[float]:
        pairs = self.toPairs(query, docs)
        scores = self.model.compute_score(pairs)
        if len(pairs) == 1:
            scores = [scores]
        return scores

    def warmup(self):
        query = "hello word?"
        docs = ["hello word, bob", "hi jack"]
        self.getScores(query, docs)

    # 每次调用都会执行实例的__call__方法
    def __call__(
            self, request: Dict[str, Union[List[bytes], List[int], List[float]]]
    ) -> Dict[str, Union[List[bytes], List[int], List[float]]]:
        start_time = time.time()

        query = request["query"][0].decode()
        docs = [t.decode() for t in request["docs"]]
        scores = self.getScores(query, docs)
        scores = [self._sigmoid(score) for score in scores]

        print_log(time.time() - start_time)
        return {
            "scores": scores
        }


if __name__ == '__main__': # 本地调试用
    # input_lists = {
    #     "query": ["hello word?".encode()],
    #     "docs": ["hello word, bob".encode(), "hi jack".encode()]
    # }
    input_lists = {
        "query": ["我吃过那些好吃的".encode()],
        "docs": [
            "山葵家的双味八拼和牛火锅很好吃".encode(),
            "昨天在大川日本料理居酒屋吃了牛肉寿喜锅和提灯，好评".encode(),
            "酒月，烧鸟，深夜食堂小酒馆，鹅肝寿司、厚切三文鱼很新鲜".encode(),
            "浙江博物馆好无聊啊".encode(),
            "周处除三害这个电影，教堂唱歌太洗脑了".encode(),
            "下周一要出差去北京，带上换洗的衣服".encode(),
            "赵本山和范伟吃白菜豆腐汤太诱人了".encode(),
        ]
    }
    handler = EndpointHandler()
    res = handler(input_lists)
    print(res)
