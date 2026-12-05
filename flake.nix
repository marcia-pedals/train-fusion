{
  description = "train-fusion: HMM fusion of Caltrain GTFS-RT feeds";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        # terraform is BSL-licensed, which nixpkgs counts as unfree (so it builds from source).
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfreePredicate = p: (nixpkgs.lib.getName p) == "terraform";
        };
        python = pkgs.python3.withPackages (ps: with ps; [
          gtfs-realtime-bindings
          protobuf
          numpy
          scipy
          polars
          pyarrow
          shapely
          pyproj
          pytest
          google-cloud-storage
          tqdm
          # phone-sensor-fusion/
          matplotlib
          # backend/ (tests and the admin CLI; the service's own pins are backend/requirements.txt)
          fastapi
          httpx
          uvicorn
          google-auth
          requests
          google-cloud-firestore
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [ python pkgs.curl pkgs.jq pkgs.just pkgs.nodejs_22
                       pkgs.google-cloud-sdk pkgs.terraform pkgs.gh
                       pkgs.ffmpeg pkgs.whisper-cpp ]  # phone-sensor-fusion/: audio decoding, transcripts
            # the phone app's Xcode project (just ios): macOS only
            ++ pkgs.lib.optional pkgs.stdenv.hostPlatform.isDarwin pkgs.xcodegen;
        };
      });
}
