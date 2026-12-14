from pyspark import SparkContext
from pyspark.streaming import StreamingContext


def main():
    sc = SparkContext("local[2]", "DataDeskFileStreamWordCount")
    ssc = StreamingContext(sc, 3)

    lines = ssc.textFileStream("file:///shared/stream_input")
    words = lines.flatMap(lambda line: line.split())
    pairs = words.map(lambda word: (word, 1))
    counts = pairs.reduceByKey(lambda left, right: left + right)

    counts.pprint()

    ssc.start()
    ssc.awaitTermination()


if __name__ == "__main__":
    main()
