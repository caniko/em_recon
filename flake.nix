{
  description = "em-recon: Hybrid GPU/CPU EM neuro-imaging segmentation and 3D reconstruction pipeline";
  # Python requirement from pyproject.toml: >=3.11,<3.14

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    harbor = {
      url = "git+https://github.com/caniko/harbor.git?ref=feat/harbor-monorepo-components&rev=7d99eb50c52d0a941e2996b97c469b32a7657ef4";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = {
    self,
    nixpkgs,
    harbor,
    treefmt-nix,
    git-hooks,
    ...
  }: let
    inherit (nixpkgs) lib;
    py = harbor.lib.python;
    imageRevision = self.rev or self.dirtyRev or "dirty";

    mkRuntimeLibs = pkgs: [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
    ];

    mkDevShells = system: let
      pkgs = py.mkPkgs {inherit system;};
      python = pkgs.python312;
      isX86Linux = system == "x86_64-linux";
      treefmtEval = treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix);
      pre-commit-check = git-hooks.lib.${system}.run {
        src = ./.;
        hooks = import ./nix/pre-commit.nix {
          inherit pkgs;
          treefmtWrapper = treefmtEval.config.build.wrapper;
        };
      };

      mkShell = {
        uvExtra ? "dev",
        extraPackages ? [],
        extraEnv ? {},
      }:
        py.mkUvDevShell {
          inherit pkgs python uvExtra extraEnv;
          devGroup = null;
          autoSync = false;
          basePackages = [pkgs.s5cmd];
          baseLibs = mkRuntimeLibs pkgs;
          extraPackages =
            [treefmtEval.config.build.wrapper]
            ++ pre-commit-check.enabledPackages
            ++ extraPackages;
          shellHookSuffix = pre-commit-check.shellHook;
        };

      cpuShell = mkShell {};
    in
      {
        cpu = cpuShell;
        default = cpuShell;
      }
      // lib.optionalAttrs isX86Linux {
        nvidia = mkShell {
          uvExtra = "gpu";
          extraPackages = [
            pkgs.cudaPackages.cuda_cudart
            pkgs.cudaPackages.cudnn
          ];
        };
      };

    mkPythonPackage = system: let
      pkgs = py.mkPkgs {inherit system;};
      python = pkgs.python312;
    in
      py.mkUvAppPackage {
        inherit pkgs python;
        name = "em-recon-cpu";
        envName = "em-recon-cpu-env";
        workspaceRoot = ./.;
        dependencies = {
          em-recon = [];
        };
        scripts = [
          "em-recon"
        ];
        runtimeLibraryPackages = mkRuntimeLibs pkgs;
      };

    mkOciImage = system: let
      pkgs = py.mkPkgs {inherit system;};
      package = self.packages.${system}.em-recon-cpu;
    in
      pkgs.dockerTools.buildLayeredImage {
        name = "ghcr.io/caniko/em-recon";
        tag = "cpu";
        created = "1970-01-01T00:00:01Z";
        contents = [
          package
          pkgs.s5cmd
          pkgs.coreutils
          pkgs.bashInteractive
          pkgs.cacert
          pkgs.tzdata
        ];
        extraCommands = ''
          mkdir -p tmp scratch shared config
          chmod 1777 tmp
        '';
        config = {
          Entrypoint = ["${package}/bin/em-recon"];
          Env = [
            "PATH=/bin"
            "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
            "TZDIR=${pkgs.tzdata}/share/zoneinfo"
            "PYTHONUNBUFFERED=1"
          ];
          Labels = {
            "org.opencontainers.image.title" = "em-recon";
            "org.opencontainers.image.description" = "Hybrid GPU/CPU EM neuro-imaging segmentation and 3D reconstruction pipeline";
            "org.opencontainers.image.source" = "https://github.com/caniko/em_recon";
            "org.opencontainers.image.revision" = imageRevision;
          };
        };
      };

    mkPythonCheckEnv = system: let
      pkgs = py.mkPkgs {inherit system;};
      python = pkgs.python312;
    in
      py.mkUvCheckEnv {
        inherit pkgs python;
        name = "em-recon-cpu-env-check";
        workspaceRoot = ./.;
        dependencies = {
          em-recon = [
            "dev"
          ];
        };
      };

    mkChecks = system: let
      pkgs = py.mkPkgs {inherit system;};
      treefmtEval = treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix);
      checkEnv = mkPythonCheckEnv system;
      package = self.packages.${system}.em-recon-cpu;
      runtimeLibPath = lib.makeLibraryPath (mkRuntimeLibs pkgs);
    in
      {
        flake-eval = pkgs.runCommand "em-recon-flake-eval" {} ''
          test -x ${package}/bin/em-recon
          ${package}/bin/em-recon --help > /dev/null
          mkdir -p $out
          echo ok > $out/result
        '';
        formatting = treefmtEval.config.build.check self;
        lint = pkgs.runCommand "em-recon-lint" {} ''
          export HOME=$TMPDIR/home
          export XDG_CACHE_HOME=$TMPDIR/cache
          export RUFF_CACHE_DIR=$TMPDIR/ruff-cache
          mkdir -p "$HOME" "$XDG_CACHE_HOME" "$RUFF_CACHE_DIR" "$out"
          cd ${./.}
          ${checkEnv}/bin/python -m ruff check src tests
          echo ok > $out/result
        '';
        offline-tests = pkgs.runCommand "em-recon-offline-tests" {} ''
          export LD_LIBRARY_PATH=${runtimeLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
          export HOME=$TMPDIR/home
          export XDG_CACHE_HOME=$TMPDIR/cache
          mkdir -p "$HOME" "$XDG_CACHE_HOME" "$out"
          cd ${./.}
          ${checkEnv}/bin/python -m pytest -p no:cacheprovider
          echo ok > $out/result
        '';
        typecheck = pkgs.runCommand "em-recon-typecheck" {} ''
          export HOME=$TMPDIR/home
          export XDG_CACHE_HOME=$TMPDIR/cache
          export MYPY_CACHE_DIR=$TMPDIR/mypy-cache
          mkdir -p "$HOME" "$XDG_CACHE_HOME" "$MYPY_CACHE_DIR" "$out"
          cd ${./.}
          ${checkEnv}/bin/python -m mypy src tests
          echo ok > $out/result
        '';
      }
      // lib.optionalAttrs (lib.hasSuffix "-linux" system) {
        oci-em-recon-check = let
          ociImage = self.packages.${system}.oci-em-recon;
        in
          pkgs.runCommand "em-recon-oci-check" {
            nativeBuildInputs = [pkgs.gnutar pkgs.jq];
          } ''
            config_path="$(tar -xOf ${ociImage} manifest.json | jq -r '.[0].Config')"
            config_json="$(tar -xOf ${ociImage} "$config_path")"
            printf '%s' "$config_json" | jq -e '
              .config.Labels["org.opencontainers.image.source"] == "https://github.com/caniko/em_recon"
              and (.config.Labels["org.opencontainers.image.revision"] | length > 0)
              and (.config.Entrypoint[0] | endswith("/bin/em-recon"))
            ' > /dev/null
            mkdir -p $out
            echo ok > $out/result
          '';
      };
  in {
    devShells = py.forAllSystems mkDevShells;

    packages = py.forPackageSystems (
      system: let
        package = mkPythonPackage system;
      in
        {
          em-recon-cpu = package;
          default = package;
        }
        // lib.optionalAttrs (lib.hasSuffix "-linux" system) {
          oci-em-recon = mkOciImage system;
        }
    );

    apps = py.forPackageSystems (
      system: let
        package = self.packages.${system}.em-recon-cpu;
      in {
        em-recon-cpu = {
          type = "app";
          program = "${package}/bin/em-recon";
          meta.description = "Hybrid GPU/CPU EM reconstruction CLI (CPU runtime)";
        };
        default = self.apps.${system}.em-recon-cpu;
      }
    );

    formatter = py.forAllSystems (
      system: let
        pkgs = py.mkPkgs {inherit system;};
        treefmtEval = treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix);
      in
        treefmtEval.config.build.wrapper
    );

    checks = py.forPackageSystems mkChecks;
  };
}
