from pyspark import SparkContext
from pyspark.streaming import StreamingContext


def main():
    sc = SparkContext("local[2]", "DataDeskSocketWordCount")
    ssc = StreamingContext(sc, 1)

    lines = ssc.socketTextStream("localhost", 9999)
    words = lines.flatMap(lambda line: line.split())
    pairs = words.map(lambda word: (word, 1))
    word_counts = pairs.reduceByKey(lambda left, right: left + right)

    word_counts.pprint()

    ssc.start()
    ssc.awaitTermination()


if __name__ == "__main__":
    main()
