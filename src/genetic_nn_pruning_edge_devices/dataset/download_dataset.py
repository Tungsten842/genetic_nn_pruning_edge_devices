import dataset_tools as dtools


def main():
    dtools.download(dataset="BDD100K: Images 10K", dst_dir="datasets")


if __name__ == "__main__":
    main()
