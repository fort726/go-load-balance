FROM alpine:3.24

ARG APP_VER=0.2.2

COPY cmd/lb /bin/lb

ENTRYPOINT ["/bin/lb"]
